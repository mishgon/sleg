"""Fixed operations for offline Researcher commands. No caller-supplied URLs."""

import asyncio
import fcntl
import json
import sys
import time
from contextlib import asynccontextmanager

from eval_server import ROOT, EvalState

EMBED_WORKER = ROOT / "src/embed.py"


async def local_embeddings(texts):
    """Keep blocking embedding retries outside the event loop's thread pool."""
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        EMBED_WORKER,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await proc.communicate(json.dumps(texts).encode())
        if proc.returncode:
            raise RuntimeError(f"Embedding worker failed: {err.decode()[-500:]}")
        return json.loads(out)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.communicate()


class Budget:
    def __init__(self, deadline, initial, hours_pp, week_pp):
        self.deadline = deadline
        delta = {"5h": hours_pp, "week": week_pp}
        self.limits = {k: min(80, initial[k] + d) for k, d in delta.items() if k in initial}
        self.usage = initial
        self.update(initial)

    def update(self, usage):
        if usage.get("paid_cents") != self.usage.get("paid_cents"):
            raise RuntimeError("Grok pay-as-you-go usage changed")
        for window, limit in self.limits.items():
            if not 0 <= self.usage[window] <= usage[window] < limit:
                raise RuntimeError(
                    f"Reached quota threshold or reset: {usage}, limits {self.limits}"
                )
        self.usage = usage
        self.measured = time.monotonic()

    def remaining(self, state: EvalState):
        now = time.monotonic()
        return {
            "seconds_left": max(0, int(self.deadline - now)),
            "submissions_left": state.max_evals - state.eval_count,
            "attempts_left": state.max_attempts - state.attempt_id,
            "evaluation_in_progress": state.in_flight,
            "quota_percentage_points_left": {
                k: round(limit - self.usage[k], 3) for k, limit in self.limits.items()
            },
            "quota_reading_age_seconds": int(now - self.measured),
        }


def disconnected(job):
    try:
        with (job / "accepted").open() as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    except FileNotFoundError:
        return True


@asynccontextmanager
async def local_tools(work, state, budget, generate):
    inbox = work / ".requests"
    active = {}

    async def dispatch(op, value):
        if op == "budget":
            return budget.remaining(state)
        if op == "submit":
            status, report = await asyncio.to_thread(state.handle_eval)
            if status != 200:
                raise RuntimeError(report["error"])
            return report
        if (
            op == "generate"
            and isinstance(value, dict)
            and value.get("kind") in ("pretrained", "instruct")
            and isinstance(value.get("prompt"), str)
            and value["prompt"].strip()
        ):
            result = await generate(value)
            if "error" in result:
                raise RuntimeError(result["error"])
            return result["text"]
        if op == "embed" and isinstance(value, list) and all(isinstance(t, str) for t in value):
            return await local_embeddings(value)
        raise ValueError("Invalid local operation")

    async def respond(job, op, value):
        try:
            response = {"value": await dispatch(op, value)}
        except Exception as exc:  # noqa: BLE001 - return local service errors to the caller
            response = {"error": str(exc)}
        try:
            tmp = job / "result"
            with tmp.open("x") as f:
                json.dump(response, f)
            tmp.rename(job / "response")
        except FileNotFoundError:
            pass  # Client exited.

    async def serve():
        while True:
            for job, (op, task) in list(active.items()):
                if task.done():
                    del active[job]
                    task.result()
                elif op != "submit" and disconnected(job):
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    del active[job]
            for path in inbox.glob("*/request"):
                if path.is_symlink() or path.parent.is_symlink():
                    continue
                try:
                    path.rename(path.with_name("accepted"))
                    op, value = json.loads(path.with_name("accepted").read_text())
                except (FileNotFoundError, ValueError):
                    continue
                job = path.parent
                active[job] = (op, asyncio.create_task(respond(job, op, value)))
            await asyncio.sleep(0.05)

    async with asyncio.TaskGroup() as group:
        poll = group.create_task(serve())
        try:
            yield
        finally:
            poll.cancel()
            for op, task in active.values():
                if op != "submit":
                    task.cancel()
            await asyncio.gather(*(task for _, task in active.values()), return_exceptions=True)
