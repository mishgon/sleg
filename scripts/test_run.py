"""Offline integration tests. No subscription, API key or GPU required."""

import asyncio
import io
import json
import os
import tempfile
import time
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import codex
import grok
import run
import vllm_backend


class VllmBackendTests(unittest.IsolatedAsyncioTestCase):
    async def test_vllm_pretrained_and_instruct_endpoints(self):
        seen = []

        def fake_urlopen(request, timeout):
            self.assertEqual(timeout, vllm_backend.REQUEST_TIMEOUT)
            body = json.loads(request.data.decode("utf-8"))
            seen.append((request.full_url, body))
            if request.full_url.endswith("/chat/completions"):
                return io.BytesIO(
                    json.dumps({"choices": [{"message": {"content": " chat reply "}}]}).encode()
                )
            return io.BytesIO(json.dumps({"choices": [{"text": " raw continuation "}]}).encode())

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            raw = vllm_backend.complete(
                {
                    "kind": "pretrained",
                    "prompt": "Example 1:\n",
                    "temperature": 1.1,
                    "top_p": 0.95,
                    "max_tokens": 128,
                    "stop": ["\n---"],
                    "seed": 7,
                }
            )
            chat = vllm_backend.complete(
                {
                    "kind": "instruct",
                    "prompt": "Write one query",
                    "system_prompt": "Be concise",
                    "temperature": 0.8,
                    "max_tokens": 256,
                    "seed": 9,
                }
            )

        self.assertEqual(raw, "raw continuation")
        self.assertEqual(chat, "chat reply")
        self.assertTrue(seen[0][0].endswith("/completions"))
        self.assertEqual(seen[0][1]["model"], "google/gemma-4-31B")
        self.assertEqual(seen[0][1]["stop"], ["\n---"])
        self.assertEqual(seen[0][1]["seed"], 7)
        self.assertTrue(seen[1][0].endswith("/chat/completions"))
        self.assertEqual(seen[1][1]["model"], "google/gemma-4-31B-it")
        self.assertEqual(seen[1][1]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(seen[1][1]["messages"][0], {"role": "system", "content": "Be concise"})

    async def test_vllm_normalizes_unsigned_64bit_seeds(self):
        seen_seeds = []

        def fake_urlopen(request, timeout):
            self.assertEqual(timeout, vllm_backend.REQUEST_TIMEOUT)
            body = json.loads(request.data.decode("utf-8"))
            seen_seeds.append(body["seed"])
            if request.full_url.endswith("/chat/completions"):
                return io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())
            return io.BytesIO(json.dumps({"choices": [{"text": "ok"}]}).encode())

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            for kind in ("pretrained", "instruct"):
                vllm_backend.complete({"kind": kind, "prompt": "p", "seed": 2**63})
                vllm_backend.complete({"kind": kind, "prompt": "p", "seed": 2**64 - 1})

        self.assertEqual(seen_seeds, [0, 2**63 - 1, 0, 2**63 - 1])
        for s in seen_seeds:
            self.assertGreaterEqual(s, 0)
            self.assertLessEqual(s, 2**63 - 1)

    async def test_vllm_retries_and_fail_fast_4xx(self):
        with patch.object(vllm_backend, "complete") as send, patch("asyncio.sleep") as wait:
            send.side_effect = [HTTPError("", 503, "", {}, io.BytesIO()), URLError("reset"), "ok"]
            self.assertEqual(
                await vllm_backend.generate({"kind": "pretrained", "prompt": "hi"}), "ok"
            )
            self.assertEqual(wait.await_count, 2)
            send.side_effect = HTTPError("", 400, "", {}, io.BytesIO(b"bad prompt"))
            with self.assertRaisesRegex(RuntimeError, r"vLLM HTTP 400: bad prompt"):
                await vllm_backend.generate({"kind": "instruct", "prompt": "hi"})
            self.assertEqual(send.call_count, 4)
            send.side_effect = TimeoutError()
            with self.assertRaises(TimeoutError):
                await vllm_backend.generate({"kind": "instruct", "prompt": "hi"})
            self.assertEqual(send.call_count, 7)


class ExperimentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.args = Namespace(
            mode="agent",
            backend="codex",
            seconds=2700,
            workers=2,
            samples=3,
            attempts=2,
            submissions=1,
            hours_pp=10,
            week_pp=3,
        )
        self.enterContext(patch.object(codex, "usage", return_value={"5h": 10, "week": 5}))
        self.generate = self.enterContext(patch.object(vllm_backend, "generate", return_value="a task"))
        # Exercise the real workspace, local tools, evaluator and process supervisor.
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
        ns = {}
        exec((work / "generator.py").read_text(), ns)
        with self.assertRaises(NotImplementedError):
            ns["generate_one"](0)
        self.assertFalse((work / "g0_baseline.py").exists())

    async def test_probe_uses_staged_client(self):
        self.args.mode = "probe"
        self.assertEqual(await self.start(), "probe complete")
        self.assertEqual(self.generate.await_count, 3)
        self.assertEqual(json.loads((self.folder / "probe.json").read_text()), ["a task"] * 3)
        codex.usage.assert_not_awaited()

    async def test_worker_has_no_host_network(self):
        self.args.mode = "probe"
        original = run.sample_isolated
        code = """
import socket
def generate_one(seed):
    return ','.join(name for _, name in socket.if_nameindex())
"""

        def offline(*args, **kwargs):
            return original(*args, gen_code=code, **kwargs)

        with patch("run.sample_isolated", offline):
            await self.start()
        self.assertEqual(json.loads((self.folder / "probe.json").read_text()), ["lo"] * 3)
        self.generate.assert_not_awaited()

    async def test_local_tools_and_budget(self):
        cli = self.folder / "codex"
        cli.write_text("""#!/bin/sh
set -eu
python3 budget.py > initial.json
python3 -c 'from llm import call_pretrained_llm, call_instruct_llm; assert call_pretrained_llm("p", stop=["---"]) == "a task"; assert call_instruct_llm("q", system_prompt="s") == "a task"'
python3 -c 'from embed import embed_texts; assert embed_texts(["test"]).shape==(1,2)'
python3 -c 'from _local import request; request("fetch", "external")' 2>error && exit 1
grep -q 'Invalid local operation' error
python3 eval.py
""")
        worker = self.folder / "embed.py"
        worker.write_text("print('[[0, 1]]')")
        with patch("local_tools.EMBED_WORKER", worker):
            await self.check_scored(False)
        budget = json.loads((self.folder / "workspace/initial.json").read_text())
        self.assertEqual(budget["quota_percentage_points_left"], {"5h": 10, "week": 3})
        self.assertEqual(budget["attempts_left"], 2)
        self.assertGreater(budget["seconds_left"], 0)
        kinds = [call.args[0]["kind"] for call in self.generate.await_args_list]
        self.assertEqual(kinds, ["pretrained", "instruct"])

    async def test_local_embedding_deadline(self):
        pid = self.folder / "pid"
        worker = self.folder / "slow_embed.py"
        worker.write_text(
            f"import os, time, pathlib\npathlib.Path({str(pid)!r}).write_text(str(os.getpid()))\n"
            "time.sleep(8)\n"
        )
        (self.folder / "codex").write_text(
            "#!/bin/sh\nexec python3 -c 'from embed import embed_texts; embed_texts([str(1)])'\n"
        )
        start = time.monotonic()
        with patch("local_tools.EMBED_WORKER", worker), self.assertRaises(TimeoutError):
            await asyncio.wait_for(run.guarded(self.folder, self.args), 1)
        self.assertLess(time.monotonic() - start, 4)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)

    def test_short_grok_run_checks_final_spend(self):
        readings = [{"week": 5, "paid_cents": cents} for cents in (0, 2)]
        with (
            patch("sys.argv", ["run.py", "agent", "--backend", "grok"]),
            patch.object(run, "DATA_DIR", self.folder),
            patch.object(grok, "usage", side_effect=readings),
            patch("run.experiment", return_value="Researcher exited"),
            self.assertRaisesRegex(RuntimeError, "pay-as-you-go"),
        ):
            run.main()
        (folder,) = (self.folder / "runs").iterdir()
        self.assertIn("pay-as-you-go", json.loads((folder / "stop.json").read_text())["reason"])
        log = (folder / "quota.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["usage"] for line in log], readings)

    async def test_quota_refusal(self):
        codex.usage.return_value = {"5h": 80, "week": 4}
        with self.assertRaisesRegex(RuntimeError, "quota threshold"):
            await self.start()
        self.assertFalse((self.folder / "workspace").exists())

    async def test_stop_active_generation(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow(req):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        async def usage():
            return {"5h": 10, "week": 8} if started.is_set() else {"5h": 10, "week": 5}

        (self.folder / "codex").write_text(
            "#!/bin/sh\nexec python3 -c 'from llm import call_pretrained_llm; call_pretrained_llm(\"hi\")'\n"
        )
        self.generate.side_effect = slow
        codex.usage.side_effect = usage
        with (
            patch.object(run, "POLL_SECONDS", 0.05),
            self.assertRaisesRegex(RuntimeError, "quota threshold"),
        ):
            await self.start()
        self.assertTrue(cancelled.is_set())

    async def test_deadline_reaps_probe_without_vllm(self):
        self.args.mode = "probe"
        original = run.sample_isolated

        def blocking(*args, **kwargs):
            return original(*args, gen_code="import time; time.sleep(60)", **kwargs)

        with (
            patch("run.sample_isolated", blocking),
            patch.object(run.Workers, "_kill", wraps=run.Workers._kill) as kill,
            self.assertRaises(TimeoutError),
        ):
            await asyncio.wait_for(run.guarded(self.folder, self.args), 0.5)
        self.assertIsNotNone(kill.call_args.args[0].returncode)
        self.generate.assert_not_awaited()

    async def test_quota_stops_public_worker(self):
        cli = self.folder / "codex"
        cli.write_text("""#!/bin/sh
echo 'import time; time.sleep(60)' >generator.py
exec python3 eval.py
""")
        with (
            patch.object(run.Workers, "run", autospec=True, side_effect=run.Workers.run) as worker,
            patch.object(run.Workers, "_kill", wraps=run.Workers._kill) as kill,
            patch.object(run, "POLL_SECONDS", 0.1),
            self.assertRaisesRegex(RuntimeError, "quota threshold"),
        ):
            codex.usage.side_effect = lambda: (
                {"5h": 10, "week": 8} if worker.called else {"5h": 10, "week": 5}
            )
            await self.start()
        self.assertIsNotNone(kill.call_args.args[0].returncode)
        self.generate.assert_not_awaited()

    async def test_disconnected_requests_release_slot(self):
        path = str(self.folder / "service.sock")
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def generate(req):
            if req["prompt"] == "first":
                started.set()
                try:
                    await asyncio.sleep(60)
                finally:
                    cancelled.set()
            return req["prompt"]

        async def connect(prompt):
            reader, writer = await asyncio.open_unix_connection(path)
            data = json.dumps({"kind": "pretrained", "prompt": prompt}).encode("utf-8")
            writer.write(len(data).to_bytes(4, "big") + data)
            await writer.drain()
            return reader, writer

        self.generate.side_effect = generate
        async with asyncio.timeout(3), run.service(
            path, 1, self.folder / "calls", vllm_backend.generate
        ):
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
        self.assertEqual(
            [c.args[0]["prompt"] for c in self.generate.await_args_list], ["first", "last"]
        )

    def test_windows(self):
        for hours, week in [(20, 5), (10, 8), (9, 5), (10, 0)]:
            budget = run.Budget(100, {"5h": 10, "week": 5}, 10, 3)
            with self.assertRaises(RuntimeError):
                budget.update({"5h": hours, "week": week})

    def test_ultra_limits(self):
        for week, cents in [(5.2, 0), (2.5, 1)]:
            budget = run.Budget(100, {"week": 2.2, "paid_cents": 0}, 10, 3)
            with self.assertRaises(RuntimeError):
                budget.update({"week": week, "paid_cents": cents})

    async def test_grok_researcher_uses_local_vllm(self):
        self.args.backend = "grok"
        cli = self.folder / "grok"
        cli.write_text("""#!/bin/sh
set -eu
printf '%s\\n' "$@" > flags
python3 budget.py > budget.json
python3 -c 'from llm import call_instruct_llm; assert call_instruct_llm("test") == "a task"'
python3 eval.py
""")
        cli.chmod(0o700)
        with patch.object(grok, "usage", return_value={"week": 2.2, "paid_cents": 0}):
            await self.check_scored(False)
        work = self.folder / "workspace"
        flags = (work / "flags").read_text()
        self.assertIn("/goal ", flags)
        self.assertIn("xhigh", flags)
        self.assertIn("CreateGoal", flags)
        self.assertIn("UpdateGoal", flags)
        self.assertIn("google/gemma-4-31B", flags)
        self.assertIn("google/gemma-4-31B-it", flags)
        budget = json.loads((work / "budget.json").read_text())
        self.assertEqual(budget["quota_percentage_points_left"], {"week": 3})
        self.assertEqual(budget["submissions_left"], 1)
        self.generate.assert_awaited_once()
        codex.usage.assert_not_awaited()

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
            "n_synth": 25,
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
            self.assertEqual(score.call_args.kwargs["n_synth"], 25)
            if passed:
                self.assertEqual(private.call_args.args[2], 25)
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
