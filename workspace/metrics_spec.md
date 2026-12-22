# Evaluation Suite Specification (F_0)

Running `python3 eval.py` draws `n_synth` independent synthetic tasks via `generate_one(x_train, seed)` and compares them against a hidden held-out real validation set `X_val` (25 tasks), conditioned on `X_train` (25 tasks).

## Tests
1. **`semantic_distribution`**: Tests whether the overall semantic distribution of synthetic tasks matches `X_val` (covering topic/domain mix, internal diversity, mode structure, and absence of cluster/template collapse).
2. **`memorization`**: Tests whether nearest-neighbor semantic similarity to `X_train` matches that of held-out real tasks `X_val` (catches copying, paraphrasing, or tight clustering around `X_train`, as well as excessive drift).
3. **`length_distribution`**: Tests whether the full word-count distribution of synthetic tasks (both average length and spread/tails) matches `X_val`.

## Global Criterion
- All 3 tests are evaluated jointly on the same Monte Carlo permutations ($B = 1000$) and combined into a single multiple-testing-adjusted global p-value (**`p_global`**) on the discrete grid $\{1/(B+1), \dots, 1\}$ with conservative tie handling.
- Under the null hypothesis (synthetic tasks drawn i.i.d. from the true domain distribution $P$), $P_{H_0}(p_{\text{global}} \le \alpha) \le \alpha$ for any significance level $\alpha$.
- **Target:** `p_global >= 0.10`.
