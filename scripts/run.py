"""Run the DRACO experiment with local vLLM generation (pretrained + instruct)."""

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import signal
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import codex
import grok
import vllm_backend
from eval_server import (
    DATA_DIR,
    ROOT,
    EvalState,
    Workers,
    evaluate_once,
    sample_isolated,
)
from generation import service
from local_tools import Budget, local_tools

POLL_SECONDS = 45
PROVIDERS = {"codex": codex, "grok": grok}
PROMPT = """# Research Objective

You are studying synthetic user-request generation on DRACO (`./dataset_spec.md`).
Generating a single plausible request is easy; the real problem is **distribution
matching under independent sampling**: given only 50 real requests in D = X_dev
(`./x_dev.json`) and local access to two fixed sibling language models via
`./llm.py`, build a stateless i.i.d. program `generate_one(seed: int) -> str`
defining a sampling distribution Q that matches the full underlying population P
of held-out real requests (global semantic geometry, tail coverage, local
diversity, length profile, and novelty relative to D).

Your goal is to pass the public test (`p_global >= 0.10`).

## Generation Models (`./llm.py`)
A central tension in LLM-based distribution sampling is **entropy vs.
controllability**. You are given two sibling models from the same family so you
can study and leverage either model alone or combine their complementary
properties:
- `llm.call_pretrained_llm(prompt, *, temperature=1.0, top_p=1.0, max_tokens=512, stop=None, seed=None)`
  — raw pretrained base model (`{pretrained_model}`, `/v1/completions`, no chat
  template). Trained purely on next-token prediction without post-training
  alignment, it preserves broader pretraining entropy and distributional diversity
  (less mode collapse), though it continues text rather than following instructions.
- `llm.call_instruct_llm(prompt, *, system_prompt=None, temperature=1.0, top_p=1.0, max_tokens=1024, seed=None)`
  — instruction-tuned sibling (`{instruct_model}`, `/v1/chat/completions`, thinking
  disabled). Post-trained to follow instructions, constraints, and formatting
  reliably, though post-training can narrow output diversity and sharpen modes.

All generation model calls must go through `./llm.py`.

## Statistical Test (Conditional Joint Permutation Test)
Submit with `python3 eval.py`. Each submission compares 25 fresh synthetic requests
S with 25 hidden real requests R. Under the idealized null, both samples consist of
independent draws from the same distribution P conditional on D:
    H_0: (S_1, ..., S_25, R_1, ..., R_25) | D  ~  P^50.

The test holds D fixed so statistics can measure similarity to it. Under conditional
exchangeability, permuting the labels controls the Type-I error for a single test
even at n = 25.

All 6 upper-tail statistics (implemented in `./stats.py` and `./perm_test.py`) are evaluated
jointly on the exact same B = 1000 label permutations and combined via Westfall-Young
rank-based min-p (`p_global`), which accounts for both multiple testing and correlations
among statistics:
  1. `semantic_distribution`: Unbiased Energy Distance on L2-normalized embeddings — tests
     global topic, register, and mode-structure match.
  2. `memorization`: 1D Energy Distance on max_{{d in D}} cos(e(x), e(d)) — catches both
     semantic copying/paraphrasing of X_dev and unnatural avoidance.
  3. `length_distribution`: 1D Energy Distance on word counts — tests mean, spread, and tails.
  4. `tail_coverage`: Mean embedding distance of the worst-covered 20% real tasks (5 of 25)
     to their nearest synthetic task — catches missing rare domains or sub-modes.
  5. `local_diversity`: 1D Wasserstein-1 distance between intra-group nearest-neighbor
     embedding distances — catches template clusters and near-duplicate bursts inside S.
  6. `lexical_copying`: 1D Energy Distance on max word 5-gram Jaccard overlap with D —
     catches verbatim phrase reuse.

## Pass Criterion & Generalization
- Pass threshold: `p_global >= 0.10` on hidden `X_test_public` (25 tasks).
- Because adaptive search on `X_test_public` is exploratory, the first public PASS
  immediately locks `./generator.py` for one non-adaptive confirmation evaluation on locked
  `X_test_private` (25 tasks), plus 25 fresh samples for manual inspection.

---

# Constraints, Environment & Budgets

## Research workspace and submission
- Work offline inside this workspace. You may run local experiments and create
  helper scripts, data files and notes. Of the supplied files, edit only
  `generator.py`. Leave the `.requests/` transport directory unchanged.
- You can use `embed.py`, `stats.py` and `perm_test.py` locally.
- Implement your final method in `generator.py` as `generate_one(seed: int) -> str`.
  Return one non-empty user request per independent 64-bit seed. Keep no state
  between calls.
- During scoring, only `generator.py`, the supplied `llm.py` and `x_dev.json` are
  available alongside the Python standard library. There is no internet access.

## Budgets & Stopping Rules (Supervisor-Enforced)
- Max {submissions} scored public submissions and {attempts} total attempts (including errors).
- Shared wall-clock time ({seconds}s) and local vLLM concurrency ({workers} workers) apply
  across both local `llm.py` calls and scored evaluations. Your Researcher CLI subscription
  quota is also monitored (local vLLM generation uses no subscription quota). Run
  `python3 budget.py` anytime to check remaining time, submissions, attempts, and quota.
- Search ends on the first public PASS or when a limit is reached. Private
  confirmation and inspection samples use the remaining wall-clock time.
"""


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def tasks(split):
    return [r["problem"] for r in json.loads((DATA_DIR / f"x_{split}.json").read_text())]


def workspace(folder):
    work = folder / "workspace"
    work.mkdir()
    (work / ".requests").mkdir()
    for src, files in [
        (ROOT / "src", ["stats.py", "perm_test.py"]),
        (
            ROOT / "workspace",
            [
                "dataset_spec.md",
                "eval.py",
                "x_dev.json",
                "llm.py",
                "embed.py",
                "budget.py",
                "_local.py",
            ],
        ),
    ]:
        for name in files:
            shutil.copyfile(src / name, work / name)
            (work / name).chmod(0o444)
    (work / "generator.py").write_text(
        "def generate_one(seed: int) -> str:\n    raise NotImplementedError\n"
    )
    return work


@asynccontextmanager
async def process(*cmd, **kwargs):
    proc = await asyncio.create_subprocess_exec(*cmd, start_new_session=True, **kwargs)
    try:
        yield proc
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            await asyncio.sleep(0.5)
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()


def terminal(state):
    # The evaluator holds this lock through the final writes to disk.
    if not state.lock.acquire(blocking=False):
        return None
    try:
        if state.passed:
            return "public PASS"
        if state.eval_count >= state.max_evals or state.attempt_id >= state.max_attempts:
            return "submission budget exhausted"
    finally:
        state.lock.release()


def python_sources(work):
    for directory, children, files in os.walk(work):
        if ".requests" in children:
            children.remove(".requests")
        for name in files:
            if name.endswith(".py"):
                yield Path(directory) / name


def snapshot(work, seen):
    """Save changed Python sources, including short-lived local experiments."""
    for path in python_sources(work):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            source = path.read_bytes()
        except FileNotFoundError:
            continue
        digest = hashlib.sha256(source).hexdigest()
        if seen.get(path) != digest:
            seen[path] = digest
            target = work.parent / "history" / str(time.time_ns()) / path.relative_to(work)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source)


async def research(state, args, budget, generate):
    work = state.gen_path.parent
    seen = {}
    snapshot(work, seen)
    provider = PROVIDERS[args.backend]
    prompt = PROMPT.format(**vars(args), **state.llm_config)
    cmd = provider.researcher_command(prompt)
    async with local_tools(work, state, budget, generate):
        try:
            with (state.run_dir / "researcher.jsonl").open("w") as log:
                async with process(
                    *cmd, cwd=work, stdout=log, stdin=asyncio.subprocess.DEVNULL
                ) as proc:
                    while proc.returncode is None:
                        snapshot(work, seen)
                        reason = terminal(state)
                        if reason:
                            return reason
                        await asyncio.sleep(1)
                    if proc.returncode:
                        write(
                            state.run_dir / "researcher_error.json", {"exit_code": proc.returncode}
                        )
        finally:
            snapshot(work, seen)

    # The CLI may fail while an accepted submission is still being scored.
    if proc.returncode and not state.passed:
        raise RuntimeError(f"Researcher exited with code {proc.returncode}")
    return terminal(state) or "Researcher exited"


def confirm(state):
    folder = state.run_dir
    code = state.best_gen_file.read_text()
    meta = json.loads(state.best_meta_file.read_text())
    info = {
        "generator_sha256": meta["generator_sha256"],
        "llm_config": state.llm_config,
        "phase": "private_test_confirmation",
        "eval_split": "private",
    }
    try:
        report, _ = evaluate_once(
            state.x_ref,
            tasks("test_private"),
            state.n_synth,
            200000,
            state.n_perms,
            state.max_workers,
            gen_code=code,
            save_batch_path=folder / "batches/private_test_confirmation.json",
            batch_meta=info,
            workers=state.workers,
        )
    except Exception as exc:  # noqa: BLE001 - keep the inspection sample independent
        report = {"status": "error", "error": str(exc)}
    write(folder / "private_test_report.json", {**info, **report})
    sample, seeds = sample_isolated(
        25, 300000, state.max_workers, gen_code=code, workers=state.workers
    )
    write(
        folder / "final_synth_critic.json",
        {
            "tasks": sample,
            "task_seeds": seeds,
            "generator_sha256": meta["generator_sha256"],
            "base_seed": 300000,
        },
    )
    if report.get("status") == "error":
        raise RuntimeError(report["error"])


async def experiment(folder, args, workers, budget, generate):
    if args.mode == "audit":
        async with process(
            sys.executable,
            ROOT / "scripts/audit_suite.py",
            "--eval-g0",
            "--max-workers",
            str(args.workers),
        ) as proc:
            if await proc.wait():
                raise RuntimeError("Audit failed")
        return "audit complete"
    if args.mode == "probe":
        batch, _ = await asyncio.to_thread(
            sample_isolated,
            args.samples,
            5000,
            args.workers,
            gen_path=ROOT / "scripts/g0_baseline.py",
            workers=workers,
        )
        write(folder / "probe.json", batch)
        return "probe complete"

    state = EvalState(
        workspace(folder) / "generator.py",
        folder,
        folder.name,
        tasks("dev"),
        tasks("test_public"),
        n_synth=25,
        n_perms=1000,
        max_workers=args.workers,
        max_evals=args.submissions,
        max_attempts=args.attempts,
        alpha=0.10,
        llm_config=vllm_backend.config(),
        workers=workers,
    )
    reason = await research(state, args, budget, generate)
    if state.passed:
        await asyncio.to_thread(confirm, state)
        return "public PASS"
    if not state.eval_count:
        raise RuntimeError(f"{reason} without a completed evaluation")
    return reason


async def read_usage(folder, provider):
    values = await asyncio.wait_for(provider.usage(), 20)
    with (folder / "quota.jsonl").open("a") as f:
        print(json.dumps({"timestamp": time.time(), "usage": values}), file=f)
    return values


async def guarded(folder, args):
    deadline = time.monotonic() + args.seconds
    provider = PROVIDERS[args.backend]
    monitor_quota = args.mode == "agent"
    budget = None
    if monitor_quota:
        initial = await read_usage(folder, provider)
        budget = Budget(deadline, initial, args.hours_pp, args.week_pp)
        print(f"Usage {initial}, stop at {budget.limits}", flush=True)
    with tempfile.TemporaryDirectory(prefix="sleg_") as tmp:
        path = os.path.join(tmp, "generator.sock")
        os.environ["SLEG_SOCKET"] = path
        workers = Workers()
        run = None
        try:
            async with service(
                path, args.workers, folder / "generation.jsonl", vllm_backend.generate
            ) as generate:
                run = asyncio.create_task(experiment(folder, args, workers, budget, generate))
                while not run.done():
                    done, _ = await asyncio.wait([run], timeout=POLL_SECONDS)
                    if not done and monitor_quota:
                        budget.update(await read_usage(folder, provider))
                reason = run.result()
                if monitor_quota:
                    budget.update(await read_usage(folder, provider))
                return reason
        finally:
            # Stop generation before draining an accepted eval on quota or timeout.
            workers.stop()
            if run:
                run.cancel()
                await asyncio.gather(run, return_exceptions=True)
            del os.environ["SLEG_SOCKET"]


async def supervise(folder, args):
    task = asyncio.current_task()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    async with asyncio.timeout(args.seconds):
        return await guarded(folder, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["probe", "audit", "agent"])
    parser.add_argument("--backend", choices=PROVIDERS, default="codex")
    for name, default in [
        ("workers", 8),
        ("samples", 1),
        ("submissions", 20),
        ("attempts", 25),
        ("seconds", 10800),
        ("hours-pp", 10),
        ("week-pp", 3),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if any(v <= 0 for v in vars(args).values() if isinstance(v, int)):
        parser.error("All budgets and counts must be positive")
    provider = PROVIDERS[args.backend]
    folder = DATA_DIR / "runs" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    folder.mkdir(parents=True, mode=0o700)
    print(folder, flush=True)
    write(
        folder / "run_config.json",
        dict(**vars(args), researcher=provider.RESEARCHER, llm_config=vllm_backend.config()),
    )
    try:
        reason = asyncio.run(supervise(folder, args))
    except BaseException as exc:
        write(folder / "stop.json", {"reason": str(exc) or type(exc).__name__})
        raise
    write(folder / "stop.json", {"reason": reason})
    print(reason)


if __name__ == "__main__":
    main()
