"""Text generation through the experiment's local vLLM service (pretrained + instruct)."""

import json
import math
import os
import socket
from typing import List, Optional


def _validate_common(prompt: str, temperature: float, top_p: float, max_tokens: int, seed: Optional[int]) -> None:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or not (0.0 <= temperature <= 2.0):
        raise ValueError(f"temperature must be finite in [0.0, 2.0], got {temperature!r}")
    if not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be finite in (0.0, 1.0], got {top_p!r}")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not (1 <= max_tokens <= 4096):
        raise ValueError(f"max_tokens must be an int in [1, 4096], got {max_tokens!r}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be an int or None, got {seed!r}")


def _send(payload: dict) -> str:
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(900)
        client.connect(os.environ["SLEG_SOCKET"])
        data = json.dumps(payload).encode("utf-8")
        client.sendall(len(data).to_bytes(4, "big") + data)
        with client.makefile("rb") as stream:
            reply = json.load(stream)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["text"]


def call_pretrained_llm(
    prompt: str,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    stop: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> str:
    """Continue text with the raw pretrained base model (/v1/completions)."""
    _validate_common(prompt, temperature, top_p, max_tokens, seed)
    if stop is not None:
        if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop):
            raise ValueError("stop must be a list of nonempty strings or None")
    payload = {
        "kind": "pretrained",
        "prompt": prompt,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": max_tokens,
        "stop": stop,
        "seed": seed,
    }
    return _send(payload)


def call_instruct_llm(
    prompt: str,
    *,
    system_prompt: Optional[str] = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 1024,
    seed: Optional[int] = None,
) -> str:
    """Run a single-turn chat completion with the instruction-tuned model (/v1/chat/completions)."""
    _validate_common(prompt, temperature, top_p, max_tokens, seed)
    if system_prompt is not None and not isinstance(system_prompt, str):
        raise ValueError("system_prompt must be a string or None")
    payload = {
        "kind": "instruct",
        "prompt": prompt,
        "system_prompt": system_prompt,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": max_tokens,
        "seed": seed,
    }
    return _send(payload)
