"""Share one generation pool between the Researcher and staged workers."""

import asyncio
import json
import time
from contextlib import asynccontextmanager


@asynccontextmanager
async def service(path, workers, log, generate):
    """Share concurrency and usage accounting across local and scored generation."""
    slots = asyncio.Semaphore(workers)
    active = set()

    async def generate_limited(prompt, disconnected=lambda: False):
        async with slots:
            if disconnected():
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
            return reply

    async def respond(reader, writer, prompt):
        reply = await generate_limited(prompt, reader.at_eof)
        if reply is None:
            return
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
            yield generate_limited
        finally:
            for task in active:
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
