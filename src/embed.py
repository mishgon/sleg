"""Text embedding client for pretrained semantic embeddings (L2-normalized).

Supports two backends via environment variables:
  1. OpenAI-compatible HTTP server (recommended on H200 via vLLM serving Qwen/Qwen3-Embedding-8B):
       EMBED_BASE_URL=http://127.0.0.1:8001/v1
       EMBED_MODEL=Qwen/Qwen3-Embedding-8B
       EMBED_API_KEY=EMPTY
  2. Local in-process SentenceTransformers (if EMBED_BASE_URL is not set):
       EMBED_MODEL=Qwen/Qwen3-Embedding-8B   (or BAAI/bge-m3, etc.)
"""

import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import List, Sequence

import numpy as np

_LOCAL_MODEL = None
_LOCAL_MODEL_NAME = None


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding backend returned non-finite (NaN/Inf) values")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Embedding backend returned a zero-norm vector")
    return arr / norms


def _embed_openai_compat(
    texts: Sequence[str],
    batch_size: int = 32,
    timeout: int = 120,
    max_retries: int = 5,
) -> np.ndarray:
    base_url = os.environ["EMBED_BASE_URL"].rstrip("/")
    model = os.environ.get("EMBED_MODEL", "Qwen/Qwen3-Embedding-8B")
    api_key = os.environ.get("EMBED_API_KEY", "EMPTY")
    url = f"{base_url}/embeddings"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    all_vecs: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        payload = json.dumps({"model": model, "input": chunk}).encode("utf-8")

        for attempt in range(max_retries):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if not isinstance(data, dict) or data.get("error"):
                    raise RuntimeError(f"Embedding API error response: {data}")
                raw_items = data.get("data")
                if not isinstance(raw_items, list) or len(raw_items) != len(chunk):
                    raise RuntimeError(
                        f"Embedding API returned {len(raw_items) if isinstance(raw_items, list) else type(raw_items).__name__} "
                        f"items for chunk of size {len(chunk)}"
                    )
                items = sorted(raw_items, key=lambda item: item["index"])
                if [item.get("index") for item in items] != list(range(len(chunk))):
                    raise RuntimeError("Embedding API returned invalid or duplicate item indices")
                all_vecs.extend(item["embedding"] for item in items)
                break
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:500]
                finally:
                    exc.close()
                retryable = exc.code in (408, 429) or exc.code >= 500
                if retryable and attempt + 1 < max_retries:
                    time.sleep(2 * (2**attempt))
                    continue
                raise RuntimeError(f"Embedding HTTP {exc.code} error: {body or exc}") from exc
            except (
                urllib.error.URLError,
                http.client.IncompleteRead,
                json.JSONDecodeError,
                TimeoutError,
                OSError,
            ) as exc:
                if attempt + 1 < max_retries:
                    time.sleep(2 * (2**attempt))
                    continue
                raise RuntimeError(f"Embedding HTTP request failed: {exc}") from exc

    arr = np.asarray(all_vecs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(texts) or arr.shape[1] == 0:
        raise RuntimeError(f"Invalid embedding matrix shape: {arr.shape}")
    return _l2_normalize(arr)


def _embed_local(texts: Sequence[str]) -> np.ndarray:
    global _LOCAL_MODEL, _LOCAL_MODEL_NAME
    model_name = os.environ.get("EMBED_MODEL", "Qwen/Qwen3-Embedding-8B")
    if _LOCAL_MODEL is None or _LOCAL_MODEL_NAME != model_name:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "EMBED_BASE_URL is not set and `sentence-transformers` is not installed. "
                "Either serve an embedding model via vLLM and set EMBED_BASE_URL, "
                "or `pip install sentence-transformers`."
            ) from exc
        _LOCAL_MODEL = SentenceTransformer(model_name, trust_remote_code=True)
        _LOCAL_MODEL_NAME = model_name

    vecs = _LOCAL_MODEL.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
    arr = np.asarray(vecs, dtype=np.float64)
    return _l2_normalize(arr)


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """Return an (N, D) float64 array of L2-normalized embeddings."""
    if not texts:
        return np.empty((0, 0), dtype=np.float64)
    if os.environ.get("EMBED_BASE_URL"):
        return _embed_openai_compat(texts)
    return _embed_local(texts)


if __name__ == "__main__":
    json.dump(embed_texts(json.load(sys.stdin)).tolist(), sys.stdout)
