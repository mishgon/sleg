"""Text generation through the experiment's fixed generation service."""

import json
import os
import socket


def call_llm(prompt: str) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(900)
        client.connect(os.environ["SLEG_SOCKET"])
        data = prompt.encode()
        client.sendall(len(data).to_bytes(4, "big") + data)
        with client.makefile("rb") as stream:
            reply = json.load(stream)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["text"]
