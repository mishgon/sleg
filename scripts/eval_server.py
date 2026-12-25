#!/usr/bin/env python3
"""Isolated evaluation server for Phase 1.

Design & statistical guarantees (process/contract isolation for trusted-agent experiments;
not an OS-level container sandbox):
  - Holds X_test_public and X_test_private outside workspace/.
  - Stages the exact submitted generator source string in a fresh temporary directory containing
    ONLY {generator.py, llm.py, query-only x_dev.json} with EMBED_* and PYTHONPATH stripped,
    enforcing single-file self-containment and metric isolation by construction.
  - Controls seed, n_synth, and submission budget server-side.
  - Computes exact joint permutation tests + Westfall-Young min-p (`p_global`) on F_0,
    with `memorization` conditioned on the full visible dev set (`x_dev.json`).
  - Logs every submission + generator.py snapshot to data/runs/<run_id>/eval_log.jsonl and tracks
    the best generator automatically in data/runs/<run_id>/best_generator.py.

Can also be invoked with `--run-once --n-synth 100` for standalone verification.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm import resolve_llm_config
from perm_test import run_suite_permutation_test
from stats import build_foundation_suite

DATA_DIR = ROOT / "data"
WORKSPACE_DIR = ROOT / "workspace"

# Runs inside a fresh temporary directory containing ONLY {generator.py, llm.py, x_dev.json}
# with EMBED_* and PYTHONPATH stripped, so generator.py is self-contained and isolated by construction.
_WORKER_SCRIPT = r"""
import importlib.util, json, random, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

payload = json.loads(sys.stdin.read())
gen_path = Path(payload["gen_path"])
out_path = Path(payload["out_path"])
n = int(payload["n"])
base_seed = int(payload["base_seed"])
max_workers = int(payload["max_workers"])

sys.path.insert(0, str(gen_path.parent))
spec = importlib.util.spec_from_file_location("candidate_generator", str(gen_path))
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load {gen_path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if not hasattr(mod, "generate_one"):
    raise RuntimeError("generator.py must define generate_one(seed: int) -> str")

# Draw n independent 64-bit seeds upfront (reproducible across worker counts)
rng = random.Random(base_seed)
task_seeds = [rng.getrandbits(64) for _ in range(n)]

results = [""] * n
pool = ThreadPoolExecutor(max_workers=max_workers)
failed = False
try:
    futs = {pool.submit(mod.generate_one, task_seeds[i]): i for i in range(n)}
    for fut in as_completed(futs):
        idx = futs[fut]
        out = fut.result()
        if not isinstance(out, str) or not out.strip():
            raise RuntimeError(f"generate_one returned empty/non-string for index {idx} (seed {task_seeds[idx]})")
        results[idx] = out.strip()
except BaseException:
    failed = True
    pool.shutdown(wait=False, cancel_futures=True)
    raise
finally:
    if not failed:
        pool.shutdown(wait=True)

out_path.write_text(json.dumps({"task_seeds": task_seeds, "tasks": results}, ensure_ascii=False), encoding="utf-8")
"""


def _query_only_dev_json() -> str:
    rows = json.loads((DATA_DIR / "x_dev.json").read_text(encoding="utf-8"))
    stripped = [{"id": r["id"], "domain": r["domain"], "problem": r["problem"]} for r in rows]
    return json.dumps(stripped, indent=2, ensure_ascii=False)


def sample_isolated(
    n: int,
    base_seed: int,
    max_workers: int,
    gen_path: Path = None,
    gen_code: str = None,
    timeout: int = 900,
) -> Tuple[List[str], List[int]]:
    """Generate n independent tasks by running generator source in a clean staged directory."""
    if gen_code is None:
        if gen_path is None:
            raise ValueError("Either gen_code or gen_path must be provided")
        gen_code = gen_path.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="sleg_eval_") as tmp_dir:
        stage = Path(tmp_dir)
        staged_gen = stage / "generator.py"
        result_file = stage / "__result.json"
        staged_gen.write_text(gen_code, encoding="utf-8")
        shutil.copyfile(ROOT / "src" / "llm.py", stage / "llm.py")
        (stage / "x_dev.json").write_text(_query_only_dev_json(), encoding="utf-8")

        payload = json.dumps(
            {
                "gen_path": str(staged_gen),
                "out_path": str(result_file),
                "n": n,
                "base_seed": base_seed,
                "max_workers": max_workers,
            }
        )
        blocked_env = {"EMBED_BASE_URL", "EMBED_API_KEY", "EMBED_MODEL", "PYTHONPATH"}
        worker_env = {k: v for k, v in os.environ.items() if k not in blocked_env}
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_SCRIPT],
            input=payload,
            capture_output=True,
            text=True,
            cwd=str(stage),
            env=worker_env,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Generator subprocess failed:\n{proc.stderr.strip()}")
        if not result_file.exists():
            raise RuntimeError("Generator subprocess did not write result file")
        data = json.loads(result_file.read_text(encoding="utf-8"))
    return data["tasks"], data["task_seeds"]


def evaluate_once(
    x_ref: List[str],
    x_real: List[str],
    n_synth: int,
    base_seed: int,
    n_perms: int,
    max_workers: int,
    gen_path: Path = None,
    gen_code: str = None,
    alpha: float = 0.10,
    save_batch_path: Path = None,
    batch_meta: Dict[str, Any] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    t0 = time.time()
    x_synth, task_seeds = sample_isolated(
        gen_path=gen_path,
        gen_code=gen_code,
        n=n_synth,
        base_seed=base_seed,
        max_workers=max_workers,
    )
    # Persist paid batch BEFORE scoring so it is never lost if metrics/embeddings fail
    if save_batch_path is not None:
        save_batch_path.parent.mkdir(parents=True, exist_ok=True)
        save_batch_path.write_text(
            json.dumps(
                {
                    **(batch_meta or {}),
                    "base_seed": base_seed,
                    "task_seeds": task_seeds,
                    "tasks": x_synth,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    suite = build_foundation_suite()
    res = run_suite_permutation_test(
        suite=suite,
        x_synth=x_synth,
        x_real=x_real,
        x_ref=x_ref,
        n_perms=n_perms,
        seed=42,
        alpha=alpha,
    )
    elapsed = round(time.time() - t0, 1)
    report = {
        "seed": base_seed,
        "n_synth": res.n_synth,
        "n_real": res.n_real,
        "n_perms": res.n_perms,
        "elapsed_sec": elapsed,
        "p_global": res.p_global,
        "min_p": res.min_p,
        "passed_global": res.p_global >= alpha,
        "batch_file": str(save_batch_path) if save_batch_path is not None else None,
        "stats": res.stats,
    }
    return report, x_synth


class EvalState:
    def __init__(
        self,
        gen_path: Path,
        run_dir: Path,
        run_id: str,
        x_ref: List[str],
        x_real: List[str],
        n_synth: int,
        n_perms: int,
        max_workers: int,
        max_evals: int,
        max_attempts: int,
        alpha: float,
    ):
        self.gen_path = gen_path
        self.run_dir = run_dir
        self.run_id = run_id
        self.log_file = run_dir / "eval_log.jsonl"
        self.best_gen_file = run_dir / "best_generator.py"
        self.best_meta_file = run_dir / "best_metadata.json"
        self.x_ref = x_ref
        self.x_real = x_real
        self.n_synth = n_synth
        self.n_perms = n_perms
        self.max_workers = max_workers
        self.max_evals = max_evals
        self.max_attempts = max_attempts
        self.alpha = alpha
        self.lock = threading.Lock()
        self.attempt_id = 0
        self.eval_count = 0
        self.in_flight = False
        self.passed = False
        self.passed_eval_index = None
        self.best_p_global = -1.0
        self.best_eds: List[float] = []
        self.llm_config = resolve_llm_config()

    def _is_better(self, p_global: float, eds: List[float]) -> bool:
        if self.best_p_global < 0.0:
            return True
        if p_global > self.best_p_global + 1e-12:
            return True
        if abs(p_global - self.best_p_global) <= 1e-12 and self.best_eds:
            # Pareto tie-breaking on raw Energy Distances (no heuristic scale normalization)
            no_worse = all(new <= old + 1e-12 for new, old in zip(eds, self.best_eds))
            strictly_better = any(new < old - 1e-12 for new, old in zip(eds, self.best_eds))
            return no_worse and strictly_better
        return False

    def handle_eval(self) -> Tuple[int, Dict[str, Any]]:
        with self.lock:
            if self.passed:
                return 409, {
                    "error": f"Search already stopped: PASS achieved on eval_index={self.passed_eval_index}. No further evaluations accepted."
                }
            if self.eval_count >= self.max_evals:
                return 429, {
                    "error": f"Eval budget exhausted ({self.eval_count}/{self.max_evals}). Stop and leave your best generator in ./generator.py."
                }
            if self.attempt_id >= self.max_attempts:
                return 429, {
                    "error": f"Max attempts exhausted ({self.attempt_id}/{self.max_attempts}). Stop and inspect errors."
                }
            self.attempt_id += 1
            attempt = self.attempt_id
            next_eval_idx = self.eval_count + 1
            base_seed = 10000 + attempt * 1000
            gen_code = None
            code_sha256 = None
            batch_path = self.run_dir / "batches" / f"search_attempt{attempt}_seed{base_seed}.json"
            self.in_flight = True

            try:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                gen_code = self.gen_path.read_text(encoding="utf-8")
                code_sha256 = hashlib.sha256(gen_code.encode("utf-8")).hexdigest()[:16]
                report, _ = evaluate_once(
                    gen_code=gen_code,
                    x_ref=self.x_ref,
                    x_real=self.x_real,
                    n_synth=self.n_synth,
                    base_seed=base_seed,
                    n_perms=self.n_perms,
                    max_workers=self.max_workers,
                    alpha=self.alpha,
                    save_batch_path=batch_path,
                    batch_meta={
                        "run_id": self.run_id,
                        "phase": "search",
                        "attempt_id": attempt,
                        "generator_sha256": code_sha256,
                        "llm_config": self.llm_config,
                    },
                )
            except Exception as exc:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                with open(self.log_file, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "run_id": self.run_id,
                                "attempt_id": attempt,
                                "eval_index": None,
                                "status": "error",
                                "error": str(exc),
                                "generator_sha256": code_sha256,
                                "llm_config": self.llm_config,
                                "batch_file": str(batch_path) if batch_path.exists() else None,
                                "generator_code": gen_code,
                            }
                        )
                        + "\n"
                    )
                return 500, {
                    "error": str(exc),
                    "attempt_id": attempt,
                    "eval_count": self.eval_count,
                    "max_evals": self.max_evals,
                }
            finally:
                self.in_flight = False

            self.eval_count = next_eval_idx
            report["run_id"] = self.run_id
            report["attempt_id"] = attempt
            report["eval_index"] = self.eval_count
            report["max_evals"] = self.max_evals

            log_entry = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "run_id": self.run_id,
                "attempt_id": attempt,
                "eval_index": self.eval_count,
                "status": "ok",
                "generator_sha256": code_sha256,
                "llm_config": self.llm_config,
                "report": report,
                "generator_code": gen_code,
            }
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")

            eds = [float(s["observed"]) for s in report["stats"]]
            if report["passed_global"] or self._is_better(report["p_global"], eds):
                self.best_p_global = report["p_global"]
                self.best_eds = eds
                if report["passed_global"]:
                    self.passed = True
                    self.passed_eval_index = self.eval_count
                self.best_gen_file.write_text(gen_code, encoding="utf-8")
                self.best_meta_file.write_text(
                    json.dumps(
                        {
                            "run_id": self.run_id,
                            "status": "PASS" if report["passed_global"] else "NO_PASS",
                            "attempt_id": attempt,
                            "eval_index": self.eval_count,
                            "generator_sha256": code_sha256,
                            "llm_config": self.llm_config,
                            "p_global": report["p_global"],
                            "passed_global": report["passed_global"],
                            "batch_file": report["batch_file"],
                            "stats": report["stats"],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            public_report = {
                "run_id": self.run_id,
                "attempt_id": attempt,
                "eval_index": self.eval_count,
                "max_evals": self.max_evals,
                "seed": report["seed"],
                "n_synth": report["n_synth"],
                "n_real": report["n_real"],
                "elapsed_sec": report["elapsed_sec"],
                "p_global": report["p_global"],
                "passed_global": report["passed_global"],
                "stats": [
                    {
                        "name": s["name"],
                        "observed": s["observed"],
                        "p_value": s["p_value"],
                        "passed": s["passed"],
                    }
                    for s in report["stats"]
                ],
            }
            return 200, public_report


def make_handler(state: EvalState):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: Dict[str, Any]):
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(
                    200,
                    {
                        "status": "ok",
                        "run_id": state.run_id,
                        "in_flight": state.in_flight,
                        "eval_count": state.eval_count,
                        "max_evals": state.max_evals,
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/eval":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b""
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except Exception:
                    body = {}
                if not isinstance(body, dict) or body.get("submit") is not True:
                    self._send(
                        400,
                        {"error": 'Missing {"submit": true} payload; use `python3 eval.py` to submit (use GET /health to check server status).'},
                    )
                    return
                code, payload = state.handle_eval()
                self._send(code, payload)
            else:
                self._send(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            print(f"[eval_server] {fmt % args}", flush=True)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Hard-firewall evaluation server for Phase 1.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("EVAL_SERVER_PORT", "8765")))
    parser.add_argument("--gen-path", default=str(WORKSPACE_DIR / "generator.py"))
    parser.add_argument("--run-dir", default="", help="Per-run output directory (default: data/runs/<timestamp>)")
    parser.add_argument("--n-synth", type=int, default=int(os.environ.get("EVAL_N_SYNTH", "50")))
    parser.add_argument("--n-perms", type=int, default=1000)
    parser.add_argument("--max-workers", type=int, default=int(os.environ.get("EVAL_MAX_WORKERS", "16")))
    parser.add_argument("--max-evals", type=int, default=int(os.environ.get("EVAL_MAX_EVALS", "5")))
    parser.add_argument("--max-attempts", type=int, default=int(os.environ.get("EVAL_MAX_ATTEMPTS", "10")))
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument(
        "--eval-split",
        choices=["public", "private"],
        default="public",
        help="Hidden test split to evaluate against (default: public -> x_test_public.json)",
    )
    parser.add_argument("--run-once", action="store_true", help="Run a single evaluation and exit")
    parser.add_argument("--sample-only", action="store_true", help="Generate and save fresh tasks only (no scoring)")
    parser.add_argument("--seed", type=int, default=300000, help="Base seed for --run-once or --sample-only")
    parser.add_argument("--phase", default="confirmation", help="Phase label for batch metadata")
    parser.add_argument("--save-batch", default="", help="Optional path to save the exact evaluated synthetic batch")
    parser.add_argument("--save-critic-sample", default="", help="Optional path to save a separate inspection batch")
    args = parser.parse_args()

    x_ref = [r["problem"] for r in json.loads((DATA_DIR / "x_dev.json").read_text(encoding="utf-8"))]
    eval_split_file = DATA_DIR / ("x_test_public.json" if args.eval_split == "public" else "x_test_private.json")
    x_real = [r["problem"] for r in json.loads(eval_split_file.read_text(encoding="utf-8"))]
    gen_path = Path(args.gen_path)

    if args.sample_only:
        out_str = args.save_critic_sample or args.save_batch
        if not out_str:
            parser.error("--sample-only requires --save-critic-sample or --save-batch")
        out = Path(out_str)
        llm_cfg = resolve_llm_config()
        gen_code = gen_path.read_text(encoding="utf-8")
        code_sha = hashlib.sha256(gen_code.encode("utf-8")).hexdigest()[:16]
        tasks, task_seeds = sample_isolated(
            gen_code=gen_code,
            n=args.n_synth,
            base_seed=args.seed,
            max_workers=args.max_workers,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "phase": args.phase,
                    "base_seed": args.seed,
                    "task_seeds": task_seeds,
                    "generator_path": str(gen_path),
                    "generator_sha256": code_sha,
                    "llm_config": llm_cfg,
                    "tasks": tasks,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Saved {len(tasks)} fresh tasks (no scoring) -> {out}", flush=True)
        return

    if args.run_once:
        llm_cfg = resolve_llm_config()
        gen_code = gen_path.read_text(encoding="utf-8")
        code_sha = hashlib.sha256(gen_code.encode("utf-8")).hexdigest()[:16]
        batch_path = Path(args.save_batch) if args.save_batch else None
        report, _ = evaluate_once(
            gen_code=gen_code,
            x_ref=x_ref,
            x_real=x_real,
            n_synth=args.n_synth,
            base_seed=args.seed,
            n_perms=args.n_perms,
            max_workers=args.max_workers,
            alpha=args.alpha,
            save_batch_path=batch_path,
            batch_meta={
                "phase": args.phase,
                "eval_split": args.eval_split,
                "generator_path": str(gen_path),
                "generator_sha256": code_sha,
                "llm_config": llm_cfg,
            },
        )
        report["phase"] = args.phase
        report["eval_split"] = args.eval_split
        report["generator_sha256"] = code_sha
        report["llm_config"] = llm_cfg
        print(json.dumps(report, indent=2))
        if args.save_critic_sample:
            critic_tasks, critic_seeds = sample_isolated(
                gen_code=gen_code,
                n=len(x_real),
                base_seed=args.seed + 100000,
                max_workers=args.max_workers,
            )
            out = Path(args.save_critic_sample)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    {
                        "phase": "critic_sample",
                        "base_seed": args.seed + 100000,
                        "task_seeds": critic_seeds,
                        "generator_sha256": code_sha,
                        "tasks": critic_tasks,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print(f"Saved {len(critic_tasks)} independent inspection tasks -> {out}", file=sys.stderr)
        return

    run_id = Path(args.run_dir).name if args.run_dir else time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_dir = Path(args.run_dir) if args.run_dir else (DATA_DIR / "runs" / run_id)

    state = EvalState(
        gen_path=gen_path,
        run_dir=run_dir,
        run_id=run_id,
        x_ref=x_ref,
        x_real=x_real,
        n_synth=args.n_synth,
        n_perms=args.n_perms,
        max_workers=args.max_workers,
        max_evals=args.max_evals,
        max_attempts=args.max_attempts,
        alpha=args.alpha,
    )
    server = HTTPServer((args.host, args.port), make_handler(state))
    print(
        f"[eval_server] Listening on http://{args.host}:{args.port} "
        f"(split={args.eval_split}, n_synth={args.n_synth}, n_real={len(x_real)}, "
        f"max_evals={args.max_evals}, max_workers={args.max_workers})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
