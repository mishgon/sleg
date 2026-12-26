"""Offline integration tests. No subscription, API key or GPU required."""

import asyncio
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import run
import terra


class ExperimentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.args = Namespace(
            mode="agent", workers=2, samples=3, attempts=2, submissions=1, hours_pp=10, week_pp=3
        )
        self.enterContext(patch.object(terra, "usage", return_value=[10, 5]))
        self.generate = self.enterContext(patch.object(terra, "generate", return_value="a task"))
        # Exercise the real workspace, HTTP endpoint, evaluator and process supervisor.
        cli = self.folder / "codex"
        cli.write_text("""#!/bin/sh
set -eu
python3 eval.py || python3 eval.py || true
sleep 60
""")
        cli.chmod(0o700)
        self.enterContext(patch.dict(os.environ, PATH=f"{self.folder}:{os.environ['PATH']}"))

    async def start(self):
        return await asyncio.wait_for(run.guarded(self.folder, self.args), timeout=8)

    def test_researcher_starts_from_scratch(self):
        work = run.workspace(self.folder)
        self.assertEqual(
            (work / "generator.py").read_text().strip(),
            "def generate_one(seed: int) -> str:\n    raise NotImplementedError",
        )
        self.assertFalse((work / "g0_baseline.py").exists())

    async def test_probe_uses_staged_client(self):
        self.args.mode = "probe"
        self.assertEqual(await self.start(), "probe complete")
        self.assertEqual(self.generate.await_count, 3)
        self.assertEqual(json.loads((self.folder / "probe.json").read_text()), ["a task"] * 3)

    async def test_quota_refusal(self):
        terra.usage.return_value = [80, 4]
        with self.assertRaisesRegex(RuntimeError, "quota threshold"):
            await self.start()
        self.assertFalse((self.folder / "workspace").exists())

    async def test_stop_active_generation(self):
        self.args.mode = "probe"
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow(prompt):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        async def usage():
            return [10, 8] if started.is_set() else [10, 5]

        self.generate.side_effect = slow
        terra.usage.side_effect = usage
        with (
            patch.object(run, "POLL_SECONDS", 0.05),
            self.assertRaisesRegex(RuntimeError, "quota threshold"),
        ):
            await self.start()
        self.assertTrue(cancelled.is_set())

    async def test_deadline_reaps_probe_without_terra(self):
        self.args.mode = "probe"
        pid = self.folder / "pid"
        code = f"""
import os, time
from pathlib import Path
Path({str(pid)!r}).write_text(str(os.getpid()))
time.sleep(60)
"""
        original = run.sample_isolated

        def blocking(*args, **kwargs):
            return original(*args, gen_code=code, **kwargs)

        with patch("run.sample_isolated", blocking), self.assertRaises(TimeoutError):
            await asyncio.wait_for(run.guarded(self.folder, self.args), 0.5)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)
        self.generate.assert_not_awaited()

    async def test_quota_stops_public_worker(self):
        pid = self.folder / "pid"
        cli = self.folder / "codex"
        cli.write_text(f"""#!/bin/sh
cat >generator.py <<'PYTHON'
import os, time
from pathlib import Path
Path({str(pid)!r}).write_text(str(os.getpid()))
time.sleep(60)
PYTHON
exec python3 eval.py
""")
        terra.usage.side_effect = lambda: [10, 8] if pid.exists() else [10, 5]
        with (
            patch.object(run, "POLL_SECONDS", 0.05),
            self.assertRaisesRegex(RuntimeError, "quota threshold"),
        ):
            await self.start()
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)
        self.generate.assert_not_awaited()

    async def test_disconnected_requests_release_slot(self):
        path = str(self.folder / "service.sock")
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def generate(prompt):
            if prompt == "first":
                started.set()
                try:
                    await asyncio.sleep(60)
                finally:
                    cancelled.set()
            return prompt

        async def connect(prompt):
            reader, writer = await asyncio.open_unix_connection(path)
            data = prompt.encode()
            writer.write(len(data).to_bytes(4, "big") + data)
            await writer.drain()
            return reader, writer

        self.generate.side_effect = generate
        async with asyncio.timeout(3), terra.service(path, 1, self.folder / "calls"):
            _, first = await connect("first")
            await started.wait()
            _, second = await connect("queued")
            reader, last = await connect("last")
            second.close()
            await second.wait_closed()
            first.close()
            await first.wait_closed()
            await cancelled.wait()
            self.assertEqual(json.loads(await reader.read()), {"text": "last"})
            last.close()
            await last.wait_closed()
        self.assertEqual([c.args[0] for c in self.generate.await_args_list], ["first", "last"])

    def test_windows(self):
        for values in ([20, 5], [10, 8], [9, 5], [10, 0]):
            with self.assertRaises(RuntimeError):
                run.check_usage(values, [10, 5], [20, 8])

    async def test_attempt_limit(self):
        with patch("eval_server.evaluate_once", side_effect=RuntimeError("test")) as score:
            with self.assertRaisesRegex(RuntimeError, "without a completed"):
                await self.start()
            self.assertEqual(score.call_count, 2)
        self.assertFalse((self.folder / "best_generator.py").exists())

    async def check_scored(self, passed):
        report = {
            "p_global": 0.2 if passed else 0.01,
            "passed_global": passed,
            "stats": [],
            "batch_file": "test",
            "seed": 1,
            "n_synth": 50,
            "n_real": 25,
            "elapsed_sec": 1,
        }
        with (
            patch("eval_server.evaluate_once", return_value=(report, [])) as score,
            patch("run.evaluate_once", return_value=(report, [])) as private,
            patch("run.sample_isolated", return_value=([], [])) as sample,
        ):
            reason = await self.start()
            self.assertEqual(reason, "public PASS" if passed else "submission budget exhausted")
            score.assert_called_once()
            self.assertEqual(private.call_count, int(passed))
            self.assertEqual(sample.call_count, int(passed))
            self.assertEqual((self.folder / "private_test_report.json").exists(), passed)
            self.assertTrue((self.folder / "best_generator.py").exists())

    async def test_public_pass(self):
        await self.check_scored(True)

    async def test_pass_survives_cli_failure(self):
        (self.folder / "codex").write_text("#!/bin/sh\npython3 eval.py && exit 7\n")
        await self.check_scored(True)
        error = json.loads((self.folder / "researcher_error.json").read_text())
        self.assertEqual(error["exit_code"], 7)

    async def test_public_fail(self):
        await self.check_scored(False)
