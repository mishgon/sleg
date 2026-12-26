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
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from terra import CONFIG
from perm_test import run_suite_permutation_test
from stats import build_foundation_suite

DATA_DIR = ROOT / "data"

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


class Workers:
    """Own the synchronous subprocesses used by evaluation threads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = set()
        self.stopped = False

    def stop(self):
        with self.lock:
            self.stopped = True
            active = list(self.active)
            for proc in active:
                self._kill(proc)
        for proc in active:
            proc.wait()

    @staticmethod
    def _kill(proc):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def run(self, cmd, payload, timeout=900, **kwargs):
        with self.lock:
            if self.stopped:
                raise RuntimeError("Experiment stopped")
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True, **kwargs,
            )
            self.active.add(proc)
        with proc:
            try:
                stdout, stderr = proc.communicate(payload, timeout=timeout)
            finally:
                with self.lock:
                    self.active.remove(proc)
                    if proc.returncode is None:
                        self._kill(proc)
        if proc.returncode:
            raise RuntimeError(f"Worker exited with code {proc.returncode}: {stderr.strip()}")
        return stdout


def sample_isolated(
    n: int,
    base_seed: int,
    max_workers: int,
    gen_path: Path = None,
    gen_code: str = None,
    timeout: int = 900,
    workers: Workers = None,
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
        cmd = [sys.executable, "-c", _WORKER_SCRIPT]
        if workers is None:
            # The audit CLI and its children share the supervisor's process group.
            subprocess.run(cmd, input=payload, text=True, cwd=stage, env=worker_env,
                           check=True, timeout=timeout, stdout=subprocess.DEVNULL)
        else:
            workers.run(cmd, payload, timeout=timeout, cwd=stage, env=worker_env)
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
    *,
    workers: Workers,
) -> Tuple[Dict[str, Any], List[str]]:
    t0 = time.time()
    x_synth, task_seeds = sample_isolated(
        gen_path=gen_path,
        gen_code=gen_code,
        n=n_synth,
        base_seed=base_seed,
        max_workers=max_workers,
        workers=workers,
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

    # Embedding I/O can also block beyond the experiment deadline.
    payload = json.dumps({
        "x_synth": x_synth, "x_real": x_real, "x_ref": x_ref,
        "n_perms": n_perms, "seed": 42, "alpha": alpha,
    })
    report = json.loads(workers.run([sys.executable, __file__], payload))
    report.update(
        seed=base_seed,
        elapsed_sec=round(time.time() - t0, 1),
        passed_global=report["p_global"] >= alpha,
        batch_file=str(save_batch_path) if save_batch_path else None,
    )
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
        workers: Workers,
    ):
        self.workers = workers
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
        self.llm_config = CONFIG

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
                    workers=self.workers,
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
                try:
                    self._send(code, payload)
                except ConnectionError:
                    pass  # The Researcher may have exited during evaluation.
            else:
                self._send(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            print(f"[eval_server] {fmt % args}", flush=True)

    return Handler


if __name__ == "__main__":
    params = json.load(sys.stdin)
    result = run_suite_permutation_test(suite=build_foundation_suite(), **params)
    print(json.dumps(asdict(result)))
