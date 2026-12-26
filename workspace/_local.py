"""File transport for tools in the offline Researcher workspace."""

import fcntl
import json
import tempfile
import time
from pathlib import Path


def request(operation, value=None):
    inbox = Path(__file__).parent / ".requests"
    with tempfile.TemporaryDirectory(dir=inbox) as directory:
        job = Path(directory)
        pending = job / "pending"
        with pending.open("w") as handle:
            # The kernel releases this lock even if the client process is killed.
            fcntl.flock(handle, fcntl.LOCK_EX)
            json.dump([operation, value], handle)
            handle.flush()
            pending.rename(job / "request")
            response = job / "response"
            deadline = time.monotonic() + 960
            while not response.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{operation} timed out")
                time.sleep(0.05)
            result = json.loads(response.read_text())
            if "error" in result:
                raise RuntimeError(result["error"])
            return result["value"]
