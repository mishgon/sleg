"""One isolated Codex App Server thread per request, using the ChatGPT login."""

import asyncio
import json
import os
import signal
from contextlib import asynccontextmanager

MODEL = "gpt-6.1-terra"
EFFORT = "low"
CONFIG = {"model": MODEL, "effort": EFFORT}


@asynccontextmanager
async def app_server():
    proc = await asyncio.create_subprocess_exec(
        "codex",
        "app-server",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
        stderr=asyncio.subprocess.DEVNULL,
        limit=8 * 1024 * 1024,
    )

    async def receive():
        line = await proc.stdout.readline()
        if not line:
            raise RuntimeError("Codex app-server disconnected")
        return json.loads(line)

    async def request(method, **params):
        msg = {"method": method, "params": params, "id": 1}
        proc.stdin.write(json.dumps(msg).encode() + b"\n")
        await proc.stdin.drain()
        while True:
            reply = await receive()
            if reply.get("id") == 1:
                if "error" in reply:
                    raise RuntimeError(reply["error"]["message"])
                return reply["result"]

    try:
        await request(
            "initialize",
            clientInfo={"name": "sleg", "version": "1"},
            capabilities={"experimentalApi": True},
        )
        proc.stdin.write(b'{"method":"initialized"}\n')
        await proc.stdin.drain()
        yield request, receive
    finally:
        if proc.returncode is None:
            os.killpg(proc.pid, signal.SIGKILL)
        await proc.wait()


async def usage():
    async with app_server() as (request, _):
        auth = await request("account/read")
        if (auth["account"] or {}).get("type") != "chatgpt":
            raise RuntimeError("Sign in to Codex with ChatGPT")
        result = await request("account/rateLimits/read", excludeResetCreditDetails=True)
        limits = result["rateLimitsByLimitId"]["codex"]
        windows = [limits[k] for k in ("primary", "secondary")]
        if [w["windowDurationMins"] for w in windows] != [300, 10080]:
            raise ValueError("Unexpected Codex quota windows")
        return {"5h": windows[0]["usedPercent"], "week": windows[1]["usedPercent"]}


async def generate(prompt):
    async with app_server() as (request, receive):
        result = await request(
            "thread/start",
            model=MODEL,
            ephemeral=True,
            allowProviderModelFallback=False,
            baseInstructions="Generate text as requested.",
            developerInstructions="Return only the requested text.",
            isolatedDynamicTools=True,
            environments=[],
            selectedCapabilityRoots=[],
        )
        if result["model"] != MODEL:
            raise RuntimeError("Unexpected generator model")
        await request(
            "turn/start",
            threadId=result["thread"]["id"],
            effort=EFFORT,
            input=[{"type": "text", "text": prompt}],
        )
        answer = ""
        while True:
            event = await receive()
            params = event.get("params", {})
            if event.get("method") == "item/completed":
                item = params["item"]
                if item["type"] == "agentMessage":
                    answer = item["text"].strip()
            if event.get("method") == "turn/completed":
                turn = params["turn"]
                if turn["status"] != "completed" or not answer:
                    raise RuntimeError(f"Terra generation failed: {turn.get('error')}")
                return answer


RESEARCHER = {"model": "gpt-6.3-astra", "effort": "persistent"}
SANDBOX_CONFIG = [
    "-c",
    'sandbox_mode="workspace-write"',
    "-c",
    "sandbox_workspace_write.network_access=false",
]


def researcher_command(prompt):
    return [
        "codex",
        "exec",
        "--model",
        RESEARCHER["model"],
        "--effort",
        RESEARCHER["effort"],
        *SANDBOX_CONFIG,
        "-c",
        'approval_policy="never"',
        "--ignore-user-config",
        "--disable",
        "apps",
        "--disable",
        "plugins",
        "--web-search",
        "disabled",
        "--no-read-memories",
        "--no-subagents",
        "--json",
        prompt,
    ]
