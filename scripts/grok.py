"""Grok Ultra Researcher CLI launcher and weekly quota monitor."""

import asyncio
import json
import os
import signal

MODEL = "grok-4.7"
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


async def invoke(cmd, cwd=None):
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
