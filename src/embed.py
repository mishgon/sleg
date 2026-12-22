"""Text embedding client for pretrained semantic embeddings (L2-normalized).

Supports two backends via environment variables:
  1. OpenAI-compatible HTTP server (recommended on H200 via vLLM serving Qwen/Qwen3-Embedding-8B):
       EMBED_BASE_URL=http://127.0.0.1:8001/v1
       EMBED_MODEL=Qwen/Qwen3-Embedding-8B
       EMBED_API_KEY=EMPTY
  2. Local in-process SentenceTransformers (if EMBED_BASE_URL is not set):
       EMBED_MODEL=Qwen/Qwen3-Embedding-8B   (or BAAI/bge-m3, etc.)
"""

import json
import os
import time
import urllib.error
import urllib.request
from typing import List, Optional, Sequence

import numpy as np

_LOCAL_MODEL = None
_LOCAL_MODEL_NAME = None


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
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
                items = sorted(data["data"], key=lambda item: item["index"])
                all_vecs.extend(item["embedding"] for item in items)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt + 1 < max_retries:
                    time.sleep(2 * (2**attempt))
                    continue
                raise RuntimeError(f"Embedding HTTP request failed: {exc}") from exc

    arr = np.asarray(all_vecs, dtype=np.float64)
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
