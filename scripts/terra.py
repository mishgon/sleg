"""One isolated Codex App Server thread per request, using the ChatGPT login."""

import asyncio
import json
import os
import signal
import time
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
        return [w["usedPercent"] for w in windows]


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


@asynccontextmanager
async def service(path, workers, log):
    """Share concurrency and usage accounting across local and scored generation."""
    slots = asyncio.Semaphore(workers)
    active = set()

    async def respond(reader, writer, prompt):
        async with slots:
            if reader.at_eof():
                return
            started = time.monotonic()
            record = {"timestamp": time.time(), "input_chars": len(prompt)}
            try:
                answer = await asyncio.wait_for(generate(prompt), 120)
                reply = {"text": answer}
                record["output_chars"] = len(answer)
            except asyncio.CancelledError:
                record["error"] = "cancelled"
                raise
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                reply = {"error": str(exc) or type(exc).__name__}
                record["error"] = reply["error"]
            finally:
                record["seconds"] = round(time.monotonic() - started, 3)
                with log.open("a") as f:
                    print(json.dumps(record), file=f)
        writer.write(json.dumps(reply).encode())
        await writer.drain()

    async def handle(reader, writer):
        task = asyncio.current_task()
        active.add(task)
        try:
            # One length-prefixed request. EOF now signals a disconnected caller.
            size = int.from_bytes(await reader.readexactly(4), "big")
            prompt = (await reader.readexactly(size)).decode()
            reply = asyncio.create_task(respond(reader, writer, prompt))
            disconnect = asyncio.create_task(reader.read(1))
            try:
                await asyncio.wait([reply, disconnect], return_when=asyncio.FIRST_COMPLETED)
                if reply.done():
                    reply.result()
            finally:
                reply.cancel()
                disconnect.cancel()
                await asyncio.gather(reply, disconnect, return_exceptions=True)
        except (OSError, asyncio.IncompleteReadError, UnicodeDecodeError):
            pass  # The client may exit before sending or reading a full frame.
        finally:
            writer.close()
            active.discard(task)

    async with await asyncio.start_unix_server(handle, path):
        try:
            yield
        finally:
            for task in active:
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
