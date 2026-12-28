"""Local vLLM generation backend serving a raw pretrained model and its instruct sibling."""

import asyncio
import json
import os
import urllib.error
import urllib.request

DEFAULT_PRETRAINED_BASE_URL = "http://127.0.0.1:8002/v1"
DEFAULT_PRETRAINED_MODEL = "google/gemma-4-31B"
DEFAULT_INSTRUCT_BASE_URL = "http://127.0.0.1:8003/v1"
DEFAULT_INSTRUCT_MODEL = "google/gemma-4-31B-it"
# Measured 8x concurrent 4096-token decode on H200 takes ~90s; fits inside generation.py's 120s deadline.
REQUEST_TIMEOUT = 115


def pretrained_base_url() -> str:
    return os.environ.get("PRETRAINED_LLM_BASE_URL", DEFAULT_PRETRAINED_BASE_URL).strip().rstrip("/")


def pretrained_model() -> str:
    return os.environ.get("PRETRAINED_LLM_MODEL", DEFAULT_PRETRAINED_MODEL).strip()


def instruct_base_url() -> str:
    return os.environ.get("INSTRUCT_LLM_BASE_URL", DEFAULT_INSTRUCT_BASE_URL).strip().rstrip("/")


def instruct_model() -> str:
    return os.environ.get("INSTRUCT_LLM_MODEL", DEFAULT_INSTRUCT_MODEL).strip()


def config() -> dict:
    return {
        "provider": "vllm",
        "pretrained_model": pretrained_model(),
        "instruct_model": instruct_model(),
    }


def _post_json(url: str, body: dict, timeout: int = REQUEST_TIMEOUT) -> dict:
    api_key = os.environ.get("VLLM_API_KEY", "EMPTY").strip() or "EMPTY"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _normalize_seed(seed) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int or None, got {seed!r}")
    return seed & ((1 << 63) - 1)


def complete(req: dict) -> str:
    kind = req.get("kind")
    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")

    temperature = float(req.get("temperature", 1.0))
    top_p = float(req.get("top_p", 1.0))
    seed = req.get("seed")
    norm_seed = _normalize_seed(seed) if seed is not None else None

    if kind == "pretrained":
        body = {
            "model": pretrained_model(),
            "prompt": prompt,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": int(req.get("max_tokens", 512)),
        }
        if req.get("stop"):
            body["stop"] = list(req["stop"])
        if norm_seed is not None:
            body["seed"] = norm_seed
        data = _post_json(f"{pretrained_base_url()}/completions", body)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("Empty choices in pretrained completion response")
        text = choices[0].get("text")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Empty pretrained completion response")
        return text.strip()

    if kind == "instruct":
        messages = []
        system_prompt = req.get("system_prompt")
        if isinstance(system_prompt, str) and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": instruct_model(),
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": int(req.get("max_tokens", 1024)),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if norm_seed is not None:
            body["seed"] = norm_seed
        data = _post_json(f"{instruct_base_url()}/chat/completions", body)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("Empty choices in instruct completion response")
        msg = choices[0].get("message") or {}
        text = msg.get("content")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Empty instruct completion response")
        return text.strip()

    raise ValueError(f"Unknown generation kind: {kind!r} (expected 'pretrained' or 'instruct')")


async def generate(req: dict) -> str:
    for attempt in range(3):
        try:
            return await asyncio.to_thread(complete, req)
        except urllib.error.HTTPError as exc:
            with exc:
                if attempt == 2 or (exc.code < 500 and exc.code not in (408, 429)):
                    body = exc.read(2048).decode(errors="replace")
                    raise RuntimeError(f"vLLM HTTP {exc.code}: {body[:300]}") from exc
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
        await asyncio.sleep(2**attempt)
    raise RuntimeError("vLLM generation failed after retries")
