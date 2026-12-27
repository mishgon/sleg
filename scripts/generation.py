"""Share one local vLLM generation pool between the Researcher and staged workers."""

import asyncio
import json
import time
from contextlib import asynccontextmanager


@asynccontextmanager
async def service(path, workers, log, generate):
    """Share concurrency and timing/usage logs across local and scored generation."""
    slots = asyncio.Semaphore(workers)
    active = set()

    async def generate_limited(req, disconnected=lambda: False):
        async with slots:
            if disconnected():
                return
            started = time.monotonic()
            prompt = req.get("prompt", "") if isinstance(req, dict) else ""
            record = {
                "timestamp": time.time(),
                "kind": req.get("kind") if isinstance(req, dict) else None,
                "input_chars": len(prompt) if isinstance(prompt, str) else 0,
            }
            try:
                answer = await asyncio.wait_for(generate(req), 120)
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
            return reply

    async def respond(reader, writer, req):
        reply = await generate_limited(req, reader.at_eof)
        if reply is None:
            return
        writer.write(json.dumps(reply).encode())
        await writer.drain()

    async def handle(reader, writer):
        task = asyncio.current_task()
        active.add(task)
        try:
            # One length-prefixed JSON request. EOF now signals a disconnected caller.
            size = int.from_bytes(await reader.readexactly(4), "big")
            req = json.loads((await reader.readexactly(size)).decode("utf-8"))
            reply = asyncio.create_task(respond(reader, writer, req))
            disconnect = asyncio.create_task(reader.read(1))
            try:
                await asyncio.wait([reply, disconnect], return_when=asyncio.FIRST_COMPLETED)
                if reply.done():
                    reply.result()
            finally:
                reply.cancel()
                disconnect.cancel()
                await asyncio.gather(reply, disconnect, return_exceptions=True)
        except (OSError, asyncio.IncompleteReadError, UnicodeDecodeError, ValueError):
            pass  # The client may exit before sending or reading a full frame.
        finally:
            writer.close()
            active.discard(task)

    async with await asyncio.start_unix_server(handle, path):
        try:
            yield generate_limited
        finally:
            for task in active:
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
