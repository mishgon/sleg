"""Unified single-turn LLM client supporting local vLLM/OpenAI servers and the `grok` CLI.

Configuration via environment variables:
  LLM_BACKEND          : "openai" (default if LLM_BASE_URL is set) or "grok" (default otherwise)
  LLM_BASE_URL         : OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1 (for vLLM/SGLang)
  LLM_MODEL            : Model ID for OpenAI backend (e.g. Qwen/Qwen3-235B-A22B-Instruct-2507)
  LLM_API_KEY          : API key for OpenAI backend (default: "EMPTY" for local vLLM)
  LLM_ALLOWED_MODELS   : Optional comma-separated allowlist of model IDs
  GROK_MODEL           : Model ID for grok CLI backend (default: "grok-4.7")
  GROK_REASONING_EFFORT: Reasoning effort for grok CLI (default: "low")
"""

import email.utils
import json
import math
import os
import random
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import List, Optional


def _get_allowed_models() -> Optional[List[str]]:
    if "LLM_ALLOWED_MODELS" not in os.environ:
        return None
    raw = os.environ["LLM_ALLOWED_MODELS"]
    models = list(dict.fromkeys(m.strip() for m in raw.split(",") if m.strip()))
    if not models:
        raise ValueError("LLM_ALLOWED_MODELS is set but contains no valid model IDs")
    return models


def _check_allowed_model(model: str) -> None:
    allowed = _get_allowed_models()
    if allowed is not None and model not in allowed:
        raise ValueError(
            f"Model {model!r} is not in LLM_ALLOWED_MODELS. Allowed models: {allowed}"
        )


def list_models(timeout: int = 30) -> List[str]:
    """Return available model IDs (from LLM_ALLOWED_MODELS if set, else queried from backend)."""
    allowed = _get_allowed_models()
    if allowed is not None:
        return list(allowed)

    backend = os.environ.get("LLM_BACKEND")
    if not backend:
        backend = "openai" if os.environ.get("LLM_BASE_URL") else "grok"

    if backend == "openai":
        base_url = os.environ["LLM_BASE_URL"].rstrip("/")
        api_key = os.environ.get("LLM_API_KEY", "EMPTY")
        req = urllib.request.Request(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"API error from /models: {data['error']}")
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise RuntimeError(f"Malformed /models response: {str(data)[:300]}")
        models = [
            item["id"].strip()
            for item in items
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()
        ]
        return list(dict.fromkeys(models))

    if backend == "grok":
        proc = subprocess.run(["grok", "models"], capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"grok models failed (code {proc.returncode}): {proc.stderr.strip()}")
        models = []
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s.startswith("- ") or s.startswith("* "):
                tok = s[2:].split()[0]
                if tok and tok != "default":
                    models.append(tok)
        return models

    raise ValueError(f"Unknown LLM_BACKEND: {backend!r} (expected 'openai' or 'grok')")


def _compute_retry_delay(attempt: int, retry_after: Optional[str] = None, max_delay: float = 60.0) -> Optional[float]:
    """Compute non-negative retry delay (seconds), or None if server Retry-After exceeds max_delay."""
    base = min(max_delay, 2.0 * (2**attempt))
    if retry_after:
        val = retry_after.strip()
        sec: Optional[float] = None
        try:
            sec = float(val)
        except ValueError:
            try:
                dt = email.utils.parsedate_to_datetime(val)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                sec = (dt - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                sec = None
        if sec is not None and math.isfinite(sec) and sec >= 0.0:
            if sec > max_delay:
                return None
            return sec + random.uniform(0.0, 2.0)
    return base + random.uniform(0.0, 2.0)


def _call_openai_compat(
    prompt: str,
    system_prompt: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.9,
    max_tokens: int = 2048,
    timeout: int = 120,
    max_retries: int = 5,
) -> str:
    base_url = os.environ["LLM_BASE_URL"].rstrip("/")
    model = model or os.environ.get("LLM_MODEL", "default")
    api_key = os.environ.get("LLM_API_KEY", "EMPTY")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")

    url = f"{base_url}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and data.get("error"):
                raise RuntimeError(f"API error in 200 response for model={model!r}: {data['error']}")
            choices = data.get("choices") if isinstance(data, dict) else None
            if not isinstance(choices, list) or not choices:
                raise RuntimeError(f"Empty/missing choices for model={model!r}: {str(data)[:300]}")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise RuntimeError(f"Malformed choice for model={model!r}: {choice!r}")
            if choice.get("finish_reason") == "length":
                raise RuntimeError(f"Truncated response (finish_reason='length') for model={model!r}")
            msg = choice.get("message")
            if not isinstance(msg, dict):
                raise RuntimeError(f"Malformed message for model={model!r}: {msg!r}")
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError(f"Empty content in chat completion response for model={model!r}")
            return content.strip()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"HTTP {exc.code} for model={model!r}: {body}")
            retryable = exc.code in (408, 429) or exc.code >= 500
            if retryable and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = _compute_retry_delay(attempt, retry_after)
                if delay is None:
                    raise RuntimeError(
                        f"HTTP {exc.code} for model={model!r}: Retry-After ({retry_after!r}) exceeds max_delay"
                    ) from exc
                time.sleep(delay)
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(_compute_retry_delay(attempt))
                continue
            raise RuntimeError(f"OpenAI-compatible LLM request failed for model={model!r}: {exc}") from exc
    raise RuntimeError(f"LLM request failed after retries: {last_err}")


def _call_grok_cli(
    prompt: str,
    system_prompt: Optional[str] = None,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    timeout: int = 120,
    max_retries: int = 5,
) -> str:
    model = model or os.environ.get("GROK_MODEL", "grok-4.7")
    reasoning_effort = reasoning_effort or os.environ.get("GROK_REASONING_EFFORT", "low")

    cmd = [
        "grok",
        "-m",
        model,
        "--reasoning-effort",
        reasoning_effort,
        "--no-memory",
        "--disable-web-search",
        "--tools",
        "",
        "--output-format",
        "plain",
    ]
    if system_prompt:
        cmd.extend(["--system-prompt", system_prompt])
    cmd.extend(["-p", prompt])

    for attempt in range(max_retries):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            if attempt + 1 < max_retries:
                time.sleep(3 * (2**attempt))
                continue
            raise RuntimeError(f"grok CLI timed out after {timeout}s") from exc

        if proc.returncode == 0:
            lines = [
                line
                for line in proc.stdout.splitlines()
                if not line.startswith("Hooks loaded with ")
                and not line.startswith("grok: couldn't check")
            ]
            return "\n".join(lines).strip()

        err = proc.stderr.strip()
        retryable = any(tok in err for tok in ("Rate limit", "Connection", "timeout", "503", "502"))
        if retryable and attempt + 1 < max_retries:
            time.sleep(5 * (2**attempt))
            continue
        raise RuntimeError(f"grok CLI failed (code {proc.returncode}): {err}")

    raise RuntimeError("grok CLI failed after retries")


def call_llm(
    prompt: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.9,
    max_tokens: int = 2048,
    timeout: int = 120,
    *,
    model: Optional[str] = None,
) -> str:
    """Run one independent single-turn LLM call using the configured backend."""
    backend = os.environ.get("LLM_BACKEND")
    if not backend:
        backend = "openai" if os.environ.get("LLM_BASE_URL") else "grok"

    if backend == "openai":
        resolved = model or os.environ.get("LLM_MODEL", "default")
        _check_allowed_model(resolved)
        return _call_openai_compat(
            prompt=prompt,
            system_prompt=system_prompt,
            model=resolved,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    if backend == "grok":
        resolved = model or os.environ.get("GROK_MODEL", "grok-4.7")
        _check_allowed_model(resolved)
        return _call_grok_cli(
            prompt=prompt,
            system_prompt=system_prompt,
            model=resolved,
            timeout=timeout,
        )
    raise ValueError(f"Unknown LLM_BACKEND: {backend!r} (expected 'openai' or 'grok')")
