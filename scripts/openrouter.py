"""Fixed OpenRouter model for the supervisor's generation service."""

import asyncio
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def api_key():
    key = os.environ.pop("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    path = Path(__file__).resolve().parents[1] / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() == "OPENROUTER_API_KEY":
                key = value.strip().strip("\"'")
                if key:
                    return key
    raise RuntimeError("Set OPENROUTER_API_KEY in .env or the environment")


def complete(prompt, model, key):
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    request.add_unredirected_header("Authorization", f"Bearer {key}")
    # Leave room for three attempts within the service's 120-second deadline.
    with urllib.request.urlopen(request, timeout=35) as response:
        result = json.load(response)
    choices = result.get("choices")
    if not choices or choices[0].get("finish_reason") != "stop":
        raise RuntimeError("OpenRouter did not finish generation")
    text = choices[0]["message"].get("content")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Empty OpenRouter response")
    return text.strip()


def generator(model):
    key = api_key()

    async def generate(prompt):
        for attempt in range(3):
            try:
                return await asyncio.to_thread(complete, prompt, model, key)
            except urllib.error.HTTPError as exc:
                with exc:
                    if attempt == 2 or (exc.code < 500 and exc.code not in (408, 429)):
                        body = exc.read(2048).decode(errors="replace").replace(key, "[redacted]")
                        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {body[:300]}") from exc
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
            await asyncio.sleep(2**attempt)

    return generate
