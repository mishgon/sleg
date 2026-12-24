"""Joint Monte Carlo permutation test with Westfall-Young rank-based min-p (`p_global`).

Every TestStatistic is permutation-equivariant:
  1. `prepare(pooled_texts, x_ref)` runs ONCE on `list(x_synth) + list(x_real)`
     completely blind to group labels, returning a precomputed object (e.g., pairwise
     distance matrix).
  2. `stat(precomputed, idx_a, idx_b) -> float` evaluates a scalar discrepancy where
     LARGER values indicate stronger departure from H_0 (e.g., unbiased Energy Distance,
     which has mean 0 under H_0 and may take small negative values).

All statistics in a suite are evaluated on the exact same B random permutations,
yielding discrete finite-sample valid Monte Carlo p-values on {1/(B+1), ..., 1}
(with conservative tie handling) and a Westfall-Young global p-value `p_global`.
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
    n_real: int
    n_perms: int
    stats: List[Dict[str, Any]]


def _upper_tail_rank_pvalues(col: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Compute conservative upper-tail rank p-values across all B+1 rows.

    For each row b in 0..B:
        p[b] = #{b' in 0..B : col[b'] >= col[b] - tol} / (B + 1)
    """
    if not np.all(np.isfinite(col)):
        raise ValueError("Non-finite statistic values in permutation test column")
    n = col.shape[0]
    asc = np.sort(col)
    first_ge = np.searchsorted(asc, col - tol, side="left")
    return (n - first_ge).astype(np.float64) / float(n)


def run_suite_permutation_test(
    suite: Sequence[TestStatistic],
    x_synth: Sequence[str],
    x_real: Sequence[str],
    x_ref: Sequence[str],
    n_perms: int = 1000,
    seed: int = 0,
    alpha: float = 0.10,
) -> SuiteResult:
    """Run a joint Monte Carlo permutation test + Westfall-Young rank-based min-p."""
    if not suite:
        raise ValueError("Test suite must be non-empty")
    if n_perms < 1:
        raise ValueError(f"n_perms must be >= 1, got {n_perms}")
    if len(x_synth) < 2 or len(x_real) < 2:
        raise ValueError(
            f"x_synth and x_real must each have at least 2 items (got {len(x_synth)}, {len(x_real)})"
        )
    if len(x_ref) < 1:
        raise ValueError("x_ref must be non-empty")

    n_s = len(x_synth)
    n_r = len(x_real)
    n_total = n_s + n_r
    pooled = list(x_synth) + list(x_real)

    prepared = [st.prepare(pooled, x_ref) for st in suite]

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

    if not np.all(np.isfinite(mat)):
        raise ValueError("Non-finite statistic value encountered during permutation test")

    p_mat = np.empty_like(mat)
    for j in range(k):
        p_mat[:, j] = _upper_tail_rank_pvalues(mat[:, j])

    row_min_p = np.min(p_mat, axis=1)
    obs_min_p = float(row_min_p[0])
    p_global = float(np.sum(row_min_p <= obs_min_p + 1e-12) / float(n_rows))

    # Keep full float precision for comparisons; round only at display time.
    stat_rows = []
    for j, st in enumerate(suite):
        pj = float(p_mat[0, j])
        stat_rows.append(
            {
                "name": st.name,
                "description": st.description,
                "observed": float(mat[0, j]),
                "p_value": pj,
                "passed": pj >= alpha,
            }
        )

    return SuiteResult(
        p_global=p_global,
        min_p=obs_min_p,
        n_synth=n_s,
        n_real=n_r,
        n_perms=n_perms,
        stats=stat_rows,
    )
