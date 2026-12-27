"""Grok Ultra pair for Linux. The CLI handles the subscription login."""

import asyncio
import json
import os
import signal
import tempfile
from pathlib import Path

MODEL = "grok-4.7"
CONFIG = {"model": MODEL, "effort": "low"}
RESEARCHER = {"model": MODEL, "effort": "xhigh", "mode": "goal"}
COMMON = [
    "grok",
    "-m",
    MODEL,
    "--sandbox",
    "strict",
    "--no-memory",
    "--no-subagents",
    "--disable-web-search",
    "--no-plan",
]


def researcher_command(prompt):
    return [
        *COMMON,
        "--reasoning-effort",
        RESEARCHER["effort"],
        "--tools",
        "Bash,Read,Write,Edit,Glob,Grep,CreateGoal,UpdateGoal",
        "--always-approve",
        "--output-format",
        "stream-json",
        "-p",
        "/goal " + prompt + "\nUse CreateGoal to activate this objective.",
    ]


# Concurrent CLI startups can race while preparing the strict sandbox.
_start_lock = asyncio.Lock()
_next_start = 0.0


async def invoke(cmd, cwd=None):
    global _next_start
    loop = asyncio.get_running_loop()
    for attempt in range(4):
        async with _start_lock:
            await asyncio.sleep(max(0, _next_start - loop.time()))
            _next_start = loop.time() + 2
        try:
            return await _invoke_once(cmd, cwd)
        except RuntimeError as exc:
            if attempt == 3 or not any(
                msg in str(exc)
                for msg in (
                    "hook write-deny plan materialization failed",
                    "background service exited during startup",
                )
            ):
                raise
            await asyncio.sleep(2**attempt)


async def _invoke_once(cmd, cwd):
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        start_new_session=True,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await proc.communicate()
        if proc.returncode:
            raise RuntimeError(f"Grok CLI exited {proc.returncode}: {stderr.decode()[-500:]}")
        return json.loads(stdout)
    finally:
        if proc.returncode is None:
            os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()


async def usage():
    data = await invoke(["grok", "usage", "--json"])
    if (
        data["status"] != "ok"
        or data["plan"] != "Ultra"
        or data["period"] != "weekly"
        or data.get("partialFailure")
    ):
        raise RuntimeError("Expected a complete Grok Ultra weekly quota reading")
    payg = data.get("payAsYouGo") or {}
    return {"week": data["usedPercent"], "paid_cents": payg.get("usedCents", 0)}


async def generate(prompt):
    with tempfile.TemporaryDirectory(prefix="sleg_grok_") as cwd:
        prompt_file = Path(cwd) / "prompt.txt"
        prompt_file.write_text(prompt)
        result = await invoke(
            [
                *COMMON,
                "--reasoning-effort",
                CONFIG["effort"],
                "--tools",
                "",
                "--disallowed-tools",
                "Shell,Await,Execute,StrReplace,Delete,ReadLints,SwitchMode,AskQuestion,"
                "CreatePlan,CallMcpTool,GetMcpTools,FetchMcpResource,ListMcpResources,"
                "GenerateImage,GenerateVideo,CreateGoal,UpdateGoal,XSearch,SendFeedback,"
                "read_file,grep,list_dir,Agent,write",
                "--permission-mode",
                "dontAsk",
                "--max-turns",
                "2",
                "--output-format",
                "json",
                "--verbatim",
                "--prompt-file",
                str(prompt_file),
            ],
            cwd,
        )
    if (
        result["is_error"]
        or result["stopReason"] != "end_turn"
        or set(result["modelUsage"]) != {MODEL}
    ):
        raise RuntimeError(
            f"Grok generation failed: stop={result['stopReason']}, "
            f"error={result['is_error']}, models={list(result['modelUsage'])}"
        )
    answer = result["result"].strip()
    if not answer:
        raise RuntimeError("Empty Grok response")
    return answer
