"""Run the DRACO experiment under one subscription budget."""

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from http.server import HTTPServer

import terra
from eval_server import (
    DATA_DIR,
    ROOT,
    EvalState,
    Workers,
    evaluate_once,
    make_handler,
    sample_isolated,
)

POLL_SECONDS = 45
RESEARCHER = {"model": "gpt-6.3-astra", "effort": "persistent"}
PROMPT = """Pass the DRACO public test (p_global >= 0.10) within {submissions} scored
submissions and {attempts} total attempts including errors. Submit with python3 eval.py.
The run stops on the first PASS or when either budget is exhausted.

Implement generate_one(seed: int) -> str in generator.py. Return one independent
synthetic user request from the same distribution as the real requests. Use only
llm.call_llm(prompt) for model calls (GPT-6.1 Terra, low). No cross-call state.
The evaluator stages only generator.py, llm.py and x_dev.json with the Python
standard library. Each submission compares 50 fresh tasks with 25 hidden tasks.
A public PASS triggers one independent private evaluation.

Stay inside this workspace. You may read dataset_spec.md, x_dev.json, eval.py,
llm.py, embed.py, stats.py and perm_test.py. Leave these files unchanged.
"""


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def tasks(split):
    return [r["problem"] for r in json.loads((DATA_DIR / f"x_{split}.json").read_text())]


def workspace(folder):
    work = folder / "workspace"
    work.mkdir()
    for src, files in [
        (ROOT / "src", ["embed.py", "stats.py", "perm_test.py", "llm.py"]),
        (ROOT / "workspace", ["dataset_spec.md", "eval.py", "x_dev.json"]),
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


def snapshot(work, seen):
    """Save changed Python sources, including short-lived local experiments."""
    for path in work.rglob("*.py"):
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


async def research(state, args):
    work = state.gen_path.parent
    seen = {}
    snapshot(work, seen)
    cmd = [
        "codex",
        "exec",
        "--model",
        RESEARCHER["model"],
        "--effort",
        RESEARCHER["effort"],
        "--sandbox",
        "workspace-write",
        "-c",
        "sandbox_workspace_write.network_access=true",
        "--web-search",
        "disabled",
        "--no-read-memories",
        "--no-subagents",
        "--json",
        PROMPT.format(**vars(args)),
    ]
    with HTTPServer(("127.0.0.1", 0), make_handler(state)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        env = dict(os.environ, EVAL_SERVER_PORT=str(server.server_port))
        try:
            with (state.run_dir / "researcher.jsonl").open("w") as log:
                async with process(
                    *cmd, cwd=work, env=env, stdout=log, stdin=asyncio.subprocess.DEVNULL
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
            # HTTPServer completes an accepted submission before shutdown.
            await asyncio.to_thread(server.shutdown)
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
        "llm_config": terra.CONFIG,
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


async def experiment(folder, args, workers):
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
        n_synth=50,
        n_perms=1000,
        max_workers=args.workers,
        max_evals=args.submissions,
        max_attempts=args.attempts,
        alpha=0.10,
        workers=workers,
    )
    reason = await research(state, args)
    if state.passed:
        await asyncio.to_thread(confirm, state)
        return "public PASS"
    if not state.eval_count:
        raise RuntimeError(f"{reason} without a completed evaluation")
    return reason


async def read_usage(folder):
    values = await asyncio.wait_for(terra.usage(), 15)
    with (folder / "quota.jsonl").open("a") as f:
        print(json.dumps({"timestamp": time.time(), "used_percent": values}), file=f)
    return values


def check_usage(current, previous, limits):
    for value, old, limit in zip(current, previous, limits):
        if value >= limit or value < old:
            raise RuntimeError(f"Codex quota threshold or reset: {current}, limits {limits}")


async def guarded(folder, args):
    previous = await read_usage(folder)
    limits = [min(80, x + d) for x, d in zip(previous, (args.hours_pp, args.week_pp))]
    check_usage(previous, previous, limits)
    print(f"5h/week used % {previous}, stop at {limits}", flush=True)
    with tempfile.TemporaryDirectory(prefix="sleg_") as tmp:
        path = os.path.join(tmp, "terra.sock")
        os.environ["SLEG_SOCKET"] = path
        workers = Workers()
        run = None
        try:
            async with terra.service(path, args.workers, folder / "generation.jsonl"):
                run = asyncio.create_task(experiment(folder, args, workers))
                while not run.done():
                    done, _ = await asyncio.wait([run], timeout=POLL_SECONDS)
                    if not done:
                        current = await read_usage(folder)
                        check_usage(current, previous, limits)
                        previous = current
                reason = run.result()
                await read_usage(folder)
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
    for name, default in [
        ("workers", 2),
        ("samples", 1),
        ("submissions", 20),
        ("attempts", 25),
        ("seconds", 2700),
        ("hours-pp", 10),
        ("week-pp", 3),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if any(v <= 0 for k, v in vars(args).items() if k != "mode"):
        parser.error("All budgets and counts must be positive")
    folder = DATA_DIR / "runs" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    folder.mkdir(parents=True, mode=0o700)
    print(folder, flush=True)
    write(
        folder / "run_config.json",
        dict(**vars(args), researcher=RESEARCHER, llm_config=terra.CONFIG),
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
