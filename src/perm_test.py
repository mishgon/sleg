"""Exact joint permutation test with Westfall-Young rank-based min-p (`p_global`).

Every TestStatistic is permutation-equivariant:
  1. `prepare(pooled_texts, x_train)` runs ONCE on `list(x_synth) + list(x_val)`
     completely blind to group labels, returning a precomputed object (e.g., pairwise
     distance matrix or per-item scalar array).
  2. `stat(precomputed, idx_a, idx_b) -> float` evaluates a scalar discrepancy where
     LARGER values indicate stronger departure from H_0 (e.g., Energy Distance >= 0,
     or |mean(A) - mean(B)| >= 0).

All statistics in a suite are evaluated on the exact same B permutations, yielding
exact per-test p-values and an exact Westfall-Young global p-value `p_global`.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence

import numpy as np


@dataclass
class TestStatistic:
    name: str
    description: str
    prepare: Callable[[Sequence[str], Sequence[str]], Any]
    stat: Callable[[Any, np.ndarray, np.ndarray], float]


@dataclass
class SuiteResult:
    p_global: float
    min_p: float
    n_synth: int
    n_val: int
    n_perms: int
    stats: List[Dict[str, Any]]


def _upper_tail_rank_pvalues(col: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Compute exact upper-tail rank p-values across all B+1 rows (handles ties conservatively).

    For each row b in 0..B:
        p[b] = #{b' in 0..B : col[b'] >= col[b] - tol} / (B + 1)
    """
    n = col.shape[0]
    order = np.argsort(-col, kind="mergesort")  # descending
    sorted_vals = col[order]

    # For ties within tol, every tied entry gets the largest (most conservative) rank count.
    counts = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[i] - sorted_vals[j] <= tol:
            j += 1
        counts[order[i:j]] = float(j)
        i = j
    return counts / float(n)


def run_suite_permutation_test(
    suite: Sequence[TestStatistic],
    x_synth: Sequence[str],
    x_val: Sequence[str],
    x_train: Sequence[str],
    n_perms: int = 1000,
    seed: int = 0,
    alpha: float = 0.10,
) -> SuiteResult:
    """Run an exact joint permutation test + Westfall-Young rank-based min-p."""
    if not suite:
        raise ValueError("Test suite must be non-empty")

    n_s = len(x_synth)
    n_v = len(x_val)
    n_total = n_s + n_v
    pooled = list(x_synth) + list(x_val)

    # Stage 1: prepare features once, strictly blind to group membership
    prepared = [st.prepare(pooled, x_train) for st in suite]

    # Stage 2: evaluate all statistics on row 0 (observed) + rows 1..n_perms (random splits)
    n_rows = n_perms + 1
    k = len(suite)
    mat = np.empty((n_rows, k), dtype=np.float64)

    obs_a = np.arange(0, n_s, dtype=np.int64)
    obs_b = np.arange(n_s, n_total, dtype=np.int64)
    for j, st in enumerate(suite):
        mat[0, j] = float(st.stat(prepared[j], obs_a, obs_b))

    rng = np.random.default_rng(seed)
    for b in range(1, n_rows):
        perm = rng.permutation(n_total)
        idx_a = perm[:n_s]
        idx_b = perm[n_s:]
        for j, st in enumerate(suite):
            mat[b, j] = float(st.stat(prepared[j], idx_a, idx_b))

    # Exact column-wise empirical p-values across all B+1 exchangeable rows
    p_mat = np.empty_like(mat)
    for j in range(k):
        p_mat[:, j] = _upper_tail_rank_pvalues(mat[:, j])

    # Westfall-Young min-p across all K statistics
    row_min_p = np.min(p_mat, axis=1)
    obs_min_p = float(row_min_p[0])
    p_global = float(np.sum(row_min_p <= obs_min_p + 1e-12) / float(n_rows))

    stat_rows = []
    for j, st in enumerate(suite):
        pj = float(p_mat[0, j])
        stat_rows.append(
            {
                "name": st.name,
                "description": st.description,
                "observed": round(float(mat[0, j]), 6),
                "p_value": round(pj, 4),
                "passed": pj >= alpha,
            }
        )

    return SuiteResult(
        p_global=round(p_global, 4),
        min_p=round(obs_min_p, 4),
        n_synth=n_s,
        n_val=n_v,
        n_perms=n_perms,
        stats=stat_rows,
    )
