"""Foundation test suite F_0 (3 complementary Energy Distance tests) + Critic helper.

Every test in F_0 (and every future Critic) is a feature map f: X -> R^d (d >= 1)
paired with the unbiased U-statistic Energy Distance ED(f_# P, f_# Q):
  1. semantic_distribution : f(x) = L2-normalized embedding(x) in R^D
  2. memorization          : f(x) = max_{t in X_train} cos(embed(x), embed(t)) in R^1
  3. length_distribution   : f(x) = word_count(x) in R^1
"""

from typing import Callable, List, Optional, Sequence, Union

import numpy as np

from embed import embed_texts
from perm_test import TestStatistic


def pairwise_euclidean(vecs: np.ndarray) -> np.ndarray:
    """Compute (N, N) Euclidean distance matrix for an (N, D) float64 array with exact zero diagonal."""
    if vecs.ndim == 1:
        dist = np.abs(vecs[:, None] - vecs[None, :])
        np.fill_diagonal(dist, 0.0)
        return dist
    sq = np.sum(vecs * vecs, axis=1, keepdims=True)
    dist2 = np.maximum(sq + sq.T - 2.0 * (vecs @ vecs.T), 0.0)
    dist = np.sqrt(dist2)
    np.fill_diagonal(dist, 0.0)
    return dist


def energy_distance_from_matrix(dist: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    """Unbiased U-statistic Energy Distance from a precomputed (N, N) distance matrix.

    ED_unbiased(A, B) = 2 * E[d(X, Y)] - E[d(X, X')] - E[d(Y, Y')],
    excluding self-pairs (diagonal zeros) so unequal group sizes have zero finite-sample bias.
    Note: under H_0, the unbiased estimator has mean 0 and can take small negative values.
    """
    na = idx_a.shape[0]
    nb = idx_b.shape[0]
    cross = dist[np.ix_(idx_a, idx_b)].sum() / float(na * nb)
    within_a = dist[np.ix_(idx_a, idx_a)].sum() / float(na * (na - 1)) if na > 1 else 0.0
    within_b = dist[np.ix_(idx_b, idx_b)].sum() / float(nb * (nb - 1)) if nb > 1 else 0.0
    return float(2.0 * cross - within_a - within_b)


def build_foundation_suite(
    embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
) -> List[TestStatistic]:
    """Build the 3-test Foundation Suite F_0, sharing embeddings across tests 1 and 2."""
    embed = embed_fn or embed_texts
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
        return pairwise_euclidean(_get_pooled_embs(pooled))

    def prep_memorization(pooled: Sequence[str], x_train: Sequence[str]) -> np.ndarray:
        embs = _get_pooled_embs(pooled)
        train_embs = _get_train_embs(x_train)
        max_sim = np.max(embs @ train_embs.T, axis=1)
        return pairwise_euclidean(max_sim)

    def prep_length_dist(pooled: Sequence[str], x_train: Sequence[str]) -> np.ndarray:
        counts = np.array([float(len(t.split())) for t in pooled], dtype=np.float64)
        return pairwise_euclidean(counts)

    return [
        TestStatistic(
            name="semantic_distribution",
            description="Overall semantic distribution match between synthetic and real tasks (topic coverage, diversity, mode structure).",
            prepare=prep_semantic_dist,
            stat=energy_distance_from_matrix,
        ),
        TestStatistic(
            name="memorization",
            description="Full distribution of nearest-neighbor semantic similarity to X_train matches held-out real tasks.",
            prepare=prep_memorization,
            stat=energy_distance_from_matrix,
        ),
        TestStatistic(
            name="length_distribution",
            description="Full word-count distribution (both mean length and spread/tails) matches held-out real tasks.",
            prepare=prep_length_dist,
            stat=energy_distance_from_matrix,
        ),
    ]


def make_critic_stat(
    name: str,
    description: str,
    featurize_fn: Callable[[str, Sequence[str]], Union[float, Sequence[float], np.ndarray]],
) -> TestStatistic:
    """Turn any feature map f(x, x_train) -> R^d (d >= 1) into an Energy Distance TestStatistic."""
    def _prep(pooled: Sequence[str], x_train: Sequence[str]) -> np.ndarray:
        feats = [np.asarray(featurize_fn(x, x_train), dtype=np.float64) for x in pooled]
        arr = np.stack(feats, axis=0)
        return pairwise_euclidean(arr)

    return TestStatistic(
        name=name,
        description=description,
        prepare=_prep,
        stat=energy_distance_from_matrix,
    )
