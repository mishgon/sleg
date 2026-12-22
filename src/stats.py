"""Foundation test suite F_0 (3 orthogonal, non-redundant tests) + Critic extension helper.

F_0:
  1. semantic_distribution : Unbiased Energy Distance in pretrained embedding space.
  2. memorization          : Two-sided mean diff of max embedding cosine similarity to X_train.
  3. length_distribution   : Unbiased 1D Energy Distance on word_count.
"""

from typing import Callable, List, Optional, Sequence

import numpy as np

from embed import embed_texts
from perm_test import TestStatistic


def pairwise_euclidean(vecs: np.ndarray) -> np.ndarray:
    """Compute exact (N, N) Euclidean distance matrix for an (N, D) float64 array."""
    sq = np.sum(vecs * vecs, axis=1, keepdims=True)
    dist2 = np.maximum(sq + sq.T - 2.0 * (vecs @ vecs.T), 0.0)
    return np.sqrt(dist2)


def energy_distance_from_matrix(dist: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    """Unbiased U-statistic Energy Distance from a precomputed (N, N) distance matrix.

    ED_unbiased(A, B) = 2 * E[d(X, Y)] - E[d(X, X')] - E[d(Y, Y')],
    excluding self-pairs (diagonal zeros) so unequal group sizes have zero finite-sample bias.
    """
    na = idx_a.shape[0]
    nb = idx_b.shape[0]
    cross = dist[np.ix_(idx_a, idx_b)].sum() / float(na * nb)
    within_a = dist[np.ix_(idx_a, idx_a)].sum() / float(na * (na - 1)) if na > 1 else 0.0
    within_b = dist[np.ix_(idx_b, idx_b)].sum() / float(nb * (nb - 1)) if nb > 1 else 0.0
    return float(2.0 * cross - within_a - within_b)


def abs_mean_diff(scores: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    return float(abs(scores[idx_a].mean() - scores[idx_b].mean()))


def build_foundation_suite(
    embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
) -> List[TestStatistic]:
    """Build the 3-test Foundation Suite F_0, sharing embeddings across tests 1 and 2."""
    embed = embed_fn or embed_texts

    # Tiny per-call cache keyed on tuple(pooled) so tests 1 & 2 embed pooled texts only once.
    cache = {}

    def _get_pooled_embs(pooled: Sequence[str]) -> np.ndarray:
        key = ("pooled", tuple(pooled))
        if key not in cache:
            cache[key] = embed(pooled)
        return cache[key]

    def _get_train_embs(x_train: Sequence[str]) -> np.ndarray:
        key = ("train", tuple(x_train))
        if key not in cache:
            cache[key] = embed(x_train)
        return cache[key]

    def prep_semantic_dist(pooled: Sequence[str], x_train: Sequence[str]) -> np.ndarray:
        embs = _get_pooled_embs(pooled)
        return pairwise_euclidean(embs)

    def prep_memorization(pooled: Sequence[str], x_train: Sequence[str]) -> np.ndarray:
        embs = _get_pooled_embs(pooled)
        train_embs = _get_train_embs(x_train)
        # Embeddings are L2-normalized, so dot product == cosine similarity.
        sims = embs @ train_embs.T
        return np.max(sims, axis=1)

    def prep_length_dist(pooled: Sequence[str], x_train: Sequence[str]) -> np.ndarray:
        counts = np.array([float(len(t.split())) for t in pooled], dtype=np.float64)
        return np.abs(counts[:, None] - counts[None, :])

    return [
        TestStatistic(
            name="semantic_distribution",
            description="Overall semantic distribution match between synthetic and real tasks (topic coverage, diversity, mode structure).",
            prepare=prep_semantic_dist,
            stat=energy_distance_from_matrix,
        ),
        TestStatistic(
            name="memorization",
            description="Nearest-neighbor semantic similarity to X_train matches held-out real tasks (neither copying/paraphrasing nor drifting).",
            prepare=prep_memorization,
            stat=abs_mean_diff,
        ),
        TestStatistic(
            name="length_distribution",
            description="Full word-count distribution (both mean length and spread/tails) matches held-out real tasks.",
            prepare=prep_length_dist,
            stat=energy_distance_from_matrix,
        ),
    ]


def make_scalar_critic_stat(
    name: str,
    description: str,
    featurize_fn: Callable[[str, Sequence[str]], float],
    mode: str = "energy",
) -> TestStatistic:
    """Helper for Phase 2: turn any per-task scalar feature f(x, x_train) -> float into a TestStatistic."""
    if mode == "energy":
        def _prep(pooled: Sequence[str], x_train: Sequence[str]) -> np.ndarray:
            vals = np.array([float(featurize_fn(x, x_train)) for x in pooled], dtype=np.float64)
            return np.abs(vals[:, None] - vals[None, :])

        return TestStatistic(
            name=name,
            description=description,
            prepare=_prep,
            stat=energy_distance_from_matrix,
        )

    if mode == "mean_diff":
        def _prep(pooled: Sequence[str], x_train: Sequence[str]) -> np.ndarray:
            return np.array([float(featurize_fn(x, x_train)) for x in pooled], dtype=np.float64)

        return TestStatistic(
            name=name,
            description=description,
            prepare=_prep,
            stat=abs_mean_diff,
        )

    raise ValueError(f"Unknown mode: {mode!r} (expected 'energy' or 'mean_diff')")
