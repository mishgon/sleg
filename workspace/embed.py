"""Use the evaluator's embedding model for local experiments."""

from collections.abc import Sequence

import numpy as np
from _local import request


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float64)
    return np.asarray(request("embed", list(texts)), dtype=np.float64)
