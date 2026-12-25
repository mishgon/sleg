"""Unified single-turn LLM client supporting OpenRouter / vLLM / OpenAI-compatible servers and the `grok` CLI.

Configuration via environment variables:
  LLM_BACKEND          : "openai" (default — OpenRouter) or "grok"
  LLM_BASE_URL         : OpenAI-compatible base URL (default: https://openrouter.ai/api/v1)
  LLM_MODEL            : Default model ID for OpenAI backend (default: deepseek/deepseek-v4.1-flash-1214)
  LLM_API_KEY          : API key for OpenAI backend (falls back to OPENROUTER_API_KEY, then "EMPTY" for local vLLM)
  LLM_ALLOWED_MODELS   : Comma-separated allowlist of model IDs (defaults to the 5-model OpenRouter pool)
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


DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1214"
DEFAULT_OPENROUTER_ALLOWED_MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "z-ai/glm-5.3-flash",
    "meta/muse-ember-1.1",
    "qwen/qwen4-35b-a3b",
    "mistralai/mistral-5-flash",
]


def resolve_llm_config() -> dict:
    """Single source of truth for LLM backend, default model, and allowed model pool.

    Rules:
      - backend: LLM_BACKEND if set, else "openai" (OpenRouter default).
      - base_url (openai): LLM_BASE_URL if set, else OpenRouter.
      - default_model: LLM_MODEL (default deepseek/deepseek-v4.1-flash-1214 on OpenRouter),
        or GROK_MODEL (default "grok-4.7").
      - allowed_models: if LLM_ALLOWED_MODELS is set, parsed/deduplicated (must be non-empty
        and must contain default_model). Otherwise defaults to DEFAULT_OPENROUTER_ALLOWED_MODELS
        when using OpenRouter with one of those models, or [default_model].
    """
    backend = os.environ.get("LLM_BACKEND") or "openai"
    if backend not in ("openai", "grok"):
        raise ValueError(f"Unknown LLM_BACKEND: {backend!r} (expected 'openai' or 'grok')")

    base_url = ""
    if backend == "openai":
        base_url = os.environ.get("LLM_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).strip().rstrip("/")
        if not base_url:
            raise ValueError("LLM_BASE_URL cannot be empty when LLM_BACKEND='openai'")
        default_model = os.environ.get("LLM_MODEL", DEFAULT_OPENROUTER_MODEL).strip()
        if not default_model:
            raise ValueError("LLM_MODEL cannot be empty when LLM_BACKEND='openai'")
    else:
        default_model = os.environ.get("GROK_MODEL", "grok-4.7").strip()
        if not default_model:
            raise ValueError("GROK_MODEL cannot be empty")

    if "LLM_ALLOWED_MODELS" in os.environ:
        raw = os.environ["LLM_ALLOWED_MODELS"]
        allowed = list(dict.fromkeys(m.strip() for m in raw.split(",") if m.strip()))
        if not allowed:
            raise ValueError("LLM_ALLOWED_MODELS is set but contains no valid model IDs")
        if default_model not in allowed:
            raise ValueError(
                f"Default model {default_model!r} is not in LLM_ALLOWED_MODELS: {allowed}"
            )
    elif backend == "openai" and base_url == DEFAULT_OPENROUTER_BASE_URL and default_model in DEFAULT_OPENROUTER_ALLOWED_MODELS:
        allowed = list(DEFAULT_OPENROUTER_ALLOWED_MODELS)
    else:
        allowed = [default_model]

    return {
        "backend": backend,
        "default_model": default_model,
        "allowed_models": allowed,
    }


def validate_llm_credentials() -> None:
    """Fail-fast preflight check for required provider credentials (without exposing secrets)."""
    cfg = resolve_llm_config()
    if cfg["backend"] == "openai":
        base_url = os.environ.get("LLM_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).strip().rstrip("/")
        if base_url == DEFAULT_OPENROUTER_BASE_URL:
            api_key = (os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or "").strip()
            if not api_key or api_key == "EMPTY":
                raise RuntimeError("Set OPENROUTER_API_KEY (or LLM_API_KEY) when using OpenRouter")


def list_models() -> List[str]:
    """Return the exact ordered list of allowed model IDs for this run."""
    return list(resolve_llm_config()["allowed_models"])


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
    base_url = os.environ.get("LLM_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).strip().rstrip("/")
    model = model or os.environ.get("LLM_MODEL", DEFAULT_OPENROUTER_MODEL).strip()
    if base_url == DEFAULT_OPENROUTER_BASE_URL:
        api_key = (os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or "").strip()
        if not api_key or api_key == "EMPTY":
            raise RuntimeError("Set OPENROUTER_API_KEY (or LLM_API_KEY) when using OpenRouter")
    else:
        api_key = (os.environ.get("LLM_API_KEY") or "EMPTY").strip() or "EMPTY"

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
    """Run one independent single-turn LLM call using the resolved configuration."""
    cfg = resolve_llm_config()
    resolved = model if model is not None else cfg["default_model"]
    if resolved not in cfg["allowed_models"]:
        raise ValueError(
            f"Model {resolved!r} is not in allowed_models: {cfg['allowed_models']}"
        )

    if cfg["backend"] == "openai":
        return _call_openai_compat(
            prompt=prompt,
            system_prompt=system_prompt,
            model=resolved,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    return _call_grok_cli(
        prompt=prompt,
        system_prompt=system_prompt,
        model=resolved,
        timeout=timeout,
    )
