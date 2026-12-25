"""Foundation test suite F_0 (6 complementary permutation tests) + Critic helper.

Foundation Suite F_0 (all computed from texts + L2-normalized embeddings, zero extra LLM calls):
  1. semantic_distribution : ED on L2-normalized embedding(x) in R^D
  2. memorization          : ED on max_{t in X_ref} cos(embed(x), embed(t)) in R^1
  3. length_distribution   : ED on word_count(x) in R^1
  4. tail_coverage         : mean distance of the worst-covered 20% real tasks to nearest synth task
  5. local_diversity       : 1D Wasserstein-1 distance between intra-group nearest-neighbor distances
  6. lexical_copying       : ED on max_{t in X_ref} Jaccard(5-grams(x), 5-grams(t)) in R^1
"""

from typing import Callable, List, Optional, Sequence, Union

import numpy as np

from embed import embed_texts
from perm_test import TestStatistic


def pairwise_euclidean(vecs: np.ndarray) -> np.ndarray:
    """Compute (N, N) Euclidean distance matrix for an (N, D) float64 array with exact zero diagonal."""
    if not np.all(np.isfinite(vecs)):
        raise ValueError("Non-finite feature values in pairwise_euclidean")
    if vecs.ndim == 1:
        dist = np.abs(vecs[:, None] - vecs[None, :])
        np.fill_diagonal(dist, 0.0)
        return dist
    centered = vecs - np.mean(vecs, axis=0, keepdims=True)
    sq = np.sum(centered * centered, axis=1, keepdims=True)
    dist2 = np.maximum(sq + sq.T - 2.0 * (centered @ centered.T), 0.0)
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
    if na < 2 or nb < 2:
        raise ValueError(f"Unbiased Energy Distance requires na >= 2 and nb >= 2 (got {na}, {nb})")
    cross = dist[np.ix_(idx_a, idx_b)].sum() / float(na * nb)
    within_a = dist[np.ix_(idx_a, idx_a)].sum() / float(na * (na - 1))
    within_b = dist[np.ix_(idx_b, idx_b)].sum() / float(nb * (nb - 1))
    return float(2.0 * cross - within_a - within_b)


def wasserstein_1d(u: np.ndarray, v: np.ndarray) -> float:
    """Exact 1D Wasserstein-1 distance between two empirical distributions (arbitrary sizes)."""
    u_sorted = np.sort(np.asarray(u, dtype=np.float64))
    v_sorted = np.sort(np.asarray(v, dtype=np.float64))
    if u_sorted.size == 0 or v_sorted.size == 0:
        raise ValueError("wasserstein_1d requires non-empty arrays")
    all_vals = np.concatenate((u_sorted, v_sorted))
    all_vals.sort(kind="mergesort")
    deltas = np.diff(all_vals)
    if deltas.size == 0:
        return 0.0
    cdf_u = np.searchsorted(u_sorted, all_vals[:-1], side="right") / float(u_sorted.size)
    cdf_v = np.searchsorted(v_sorted, all_vals[:-1], side="right") / float(v_sorted.size)
    return float(np.sum(np.abs(cdf_u - cdf_v) * deltas))


def tail_coverage_from_matrix(dist: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    """Mean distance of the worst-covered ceil(0.2 * |B|) real tasks (idx_b) to nearest synth task (idx_a)."""
    if idx_a.shape[0] < 1 or idx_b.shape[0] < 1:
        raise ValueError("tail_coverage requires non-empty groups")
    nearest = dist[np.ix_(idx_b, idx_a)].min(axis=1)
    h = (idx_b.shape[0] + 4) // 5
    return float(np.sort(nearest)[-h:].mean())


def local_diversity_from_matrix(dist: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    """1D Wasserstein-1 distance between intra-group nearest-neighbor distances (excluding self-index only)."""
    if idx_a.shape[0] < 2 or idx_b.shape[0] < 2:
        raise ValueError("local_diversity requires at least 2 items per group")

    def _nn_dists(idx: np.ndarray) -> np.ndarray:
        sub = dist[np.ix_(idx, idx)].copy()
        np.fill_diagonal(sub, np.inf)
        return sub.min(axis=1)

    return wasserstein_1d(_nn_dists(idx_a), _nn_dists(idx_b))


def _word_ngrams(text: str, n: int = 5) -> set:
    words = text.casefold().split()
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def build_foundation_suite(
    embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
) -> List[TestStatistic]:
    """Build the 6-test Foundation Suite F_0, sharing embeddings & distance matrices across tests."""
    embed = embed_fn or embed_texts
    cache = {}

    def _l2_unit(arr: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite embedding values")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0.0):
            raise ValueError("Zero-norm or non-finite-norm embedding vector encountered")
        return arr / norms

    def _get_pooled_embs(pooled: Sequence[str]) -> np.ndarray:
        key = ("pooled", tuple(pooled))
        if key not in cache:
            cache[key] = _l2_unit(embed(pooled))
        return cache[key]

    def _get_ref_embs(x_ref: Sequence[str]) -> np.ndarray:
        key = ("ref", tuple(x_ref))
        if key not in cache:
            cache[key] = _l2_unit(embed(x_ref))
        return cache[key]

    def _get_semantic_dist(pooled: Sequence[str], x_ref: Sequence[str]) -> np.ndarray:
        key = ("sem_dist", tuple(pooled))
        if key not in cache:
            cache[key] = pairwise_euclidean(_get_pooled_embs(pooled))
        return cache[key]

    def prep_memorization(pooled: Sequence[str], x_ref: Sequence[str]) -> np.ndarray:
        embs = _get_pooled_embs(pooled)
        ref_embs = _get_ref_embs(x_ref)
        max_sim = np.max(embs @ ref_embs.T, axis=1)
        return pairwise_euclidean(max_sim)

    def prep_length_dist(pooled: Sequence[str], x_ref: Sequence[str]) -> np.ndarray:
        counts = np.array([float(len(t.split())) for t in pooled], dtype=np.float64)
        return pairwise_euclidean(counts)

    def prep_lexical_copying(pooled: Sequence[str], x_ref: Sequence[str]) -> np.ndarray:
        ref_grams = [_word_ngrams(t, 5) for t in x_ref]
        scores = np.empty(len(pooled), dtype=np.float64)
        for i, text in enumerate(pooled):
            g = _word_ngrams(text, 5)
            best = 0.0
            if g:
                for rg in ref_grams:
                    if not rg:
                        continue
                    inter = len(g & rg)
                    if inter:
                        jacc = inter / float(len(g | rg))
                        if jacc > best:
                            best = jacc
            scores[i] = best
        return pairwise_euclidean(scores)

    return [
        TestStatistic(
            name="semantic_distribution",
            description="Overall semantic distribution match between synthetic and real tasks (topic coverage, diversity, mode structure).",
            prepare=_get_semantic_dist,
            stat=energy_distance_from_matrix,
        ),
        TestStatistic(
            name="memorization",
            description="Full distribution of nearest-neighbor semantic similarity to X_ref matches held-out real tasks.",
            prepare=prep_memorization,
            stat=energy_distance_from_matrix,
        ),
        TestStatistic(
            name="length_distribution",
            description="Full word-count distribution (both mean length and spread/tails) matches held-out real tasks.",
            prepare=prep_length_dist,
            stat=energy_distance_from_matrix,
        ),
        TestStatistic(
            name="tail_coverage",
            description="Mean embedding distance of the worst-covered 20% real tasks to their nearest synthetic task (catches missing rare modes).",
            prepare=_get_semantic_dist,
            stat=tail_coverage_from_matrix,
        ),
        TestStatistic(
            name="local_diversity",
            description="1D Wasserstein-1 distance between intra-group nearest-neighbor embedding distances (catches template clusters and near-duplicates).",
            prepare=_get_semantic_dist,
            stat=local_diversity_from_matrix,
        ),
        TestStatistic(
            name="lexical_copying",
            description="Full distribution of max 5-gram Jaccard overlap with X_ref matches held-out real tasks (catches verbatim phrase reuse).",
            prepare=prep_lexical_copying,
            stat=energy_distance_from_matrix,
        ),
    ]


def make_critic_stat(
    name: str,
    description: str,
    featurize_fn: Callable[[str, Sequence[str]], Union[float, Sequence[float], np.ndarray]],
) -> TestStatistic:
    """Turn any feature map f(x, x_ref) -> R^d (d >= 1) into an Energy Distance TestStatistic."""
    def _prep(pooled: Sequence[str], x_ref: Sequence[str]) -> np.ndarray:
        feats = [np.asarray(featurize_fn(x, x_ref), dtype=np.float64) for x in pooled]
        arr = np.stack(feats, axis=0)
        return pairwise_euclidean(arr)

    return TestStatistic(
        name=name,
        description=description,
        prepare=_prep,
        stat=energy_distance_from_matrix,
    )
