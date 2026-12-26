#!/usr/bin/env python3
"""Pre-flight audit of the Foundation Suite F_0.

Decouples method correctness (synthetic defects with known ground truth) from
empirical baseline evaluation (G_0):
  1. Null calibration (real vs. real): 20 random splits of X_dev into
     (ref=15, pseudo_synth=17, pseudo_val=18).
  2. Per-test sensitivity matrix on 3 controlled defects:
     - Exact copying (Uniform(X_ref)) -> `memorization` MUST reject (p <= 0.01)
     - Domain collapse (single domain only) -> `semantic_distribution` MUST reject (p <= 0.01)
     - Length collapse (all truncated to ~30 words) -> `length_distribution` MUST reject (p <= 0.01)
  3. Optional empirical baseline diagnostic (G_0): reported without asserting failure.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from embed import embed_texts
from eval_server import sample_isolated
from perm_test import run_suite_permutation_test
from stats import build_foundation_suite

DATA_DIR = ROOT / "data"
WORKSPACE_DIR = ROOT / "workspace"


def _stat_p(res, name: str) -> float:
    for s in res.stats:
        if s["name"] == name:
            return float(s["p_value"])
    raise KeyError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-null-trials", type=int, default=20)
    parser.add_argument("--n-synth", type=int, default=50)
    parser.add_argument("--n-perms", type=int, default=1000)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--eval-g0", action="store_true", help="Also run empirical G_0 baseline diagnostic")
    args = parser.parse_args()
    if args.eval_g0 and "SLEG_SOCKET" not in os.environ:
        parser.error("Run python3 scripts/run.py audit to start the quota-controlled Terra service")

    dev_rows = json.loads((DATA_DIR / "x_dev.json").read_text(encoding="utf-8"))
    x_dev = [r["problem"] for r in dev_rows]
    ref_rows = dev_rows[: len(dev_rows) // 2]
    val_rows = dev_rows[len(dev_rows) // 2 :]
    x_ref = [r["problem"] for r in ref_rows]
    x_val = [r["problem"] for r in val_rows]

    print(f"Embedding {len(x_dev)} dev tasks via configured embedding backend...")
    dev_embs = embed_texts(x_dev)
    emb_map = {text: dev_embs[i] for i, text in enumerate(x_dev)}
    print(f"Embedding dim = {dev_embs.shape[1]}\n")

    def cached_embed(texts):
        missing = [t for t in texts if t not in emb_map]
        if missing:
            vecs = embed_texts(missing)
            for t, v in zip(missing, vecs):
                emb_map[t] = v
        return np.vstack([emb_map[t] for t in texts])

    # 1. Null calibration
    print(f"=== Audit 1: Null Calibration ({args.n_null_trials} splits of X_dev: 15 ref / 17 A / 18 B) ===")
    null_p_globals = []
    for trial in range(args.n_null_trials):
        rng = random.Random(100 + trial)
        shuffled = list(x_dev)
        rng.shuffle(shuffled)
        res = run_suite_permutation_test(
            build_foundation_suite(embed_fn=cached_embed),
            shuffled[15:32],
            shuffled[32:],
            shuffled[:15],
            n_perms=args.n_perms,
            seed=trial,
        )
        null_p_globals.append(res.p_global)

    n_rej_10 = sum(1 for p in null_p_globals if p < 0.10)
    print(f"  mean(p_global) = {np.mean(null_p_globals):.3f} (expected ~0.50)")
    print(f"  rejections @ 0.10: {n_rej_10}/{args.n_null_trials} (expected ~{0.10 * args.n_null_trials:.1f})")
    null_ok = n_rej_10 <= max(5, int(0.30 * args.n_null_trials))
    print(f"  STATUS: {'PASS' if null_ok else 'WARNING'}\n")

    # 2. Per-test sensitivity matrix on 3 controlled defects
    print(f"=== Audit 2: Per-Test Sensitivity Matrix (n_synth={args.n_synth}, 25/25 dev split) ===")
    rng = random.Random(7)

    # Defect A: Exact copying of X_ref -> memorization must catch
    x_copy = [rng.choice(x_ref) for _ in range(args.n_synth)]
    res_copy = run_suite_permutation_test(
        build_foundation_suite(embed_fn=cached_embed), x_copy, x_val, x_ref, n_perms=args.n_perms, seed=42
    )

    # Defect B: Domain collapse (Finance-only tasks from X_ref) -> semantic_distribution must catch
    fin_tasks = [r["problem"] for r in ref_rows if r.get("domain") == "Finance"] or x_ref[:3]
    x_dom = [rng.choice(fin_tasks) for _ in range(args.n_synth)]
    res_dom = run_suite_permutation_test(
        build_foundation_suite(embed_fn=cached_embed), x_dom, x_val, x_ref, n_perms=args.n_perms, seed=42
    )

    # Defect C: Length collapse (truncate every task to 25 words) -> length_distribution must catch
    x_short = [" ".join(rng.choice(x_ref).split()[:25]) for _ in range(args.n_synth)]
    res_len = run_suite_permutation_test(
        build_foundation_suite(embed_fn=cached_embed), x_short, x_val, x_ref, n_perms=args.n_perms, seed=42
    )

    checks = [
        ("Exact copying (mem)", res_copy, "memorization"),
        ("Exact copying (lex)", res_copy, "lexical_copying"),
        ("Domain collapse (sem)", res_dom, "semantic_distribution"),
        ("Domain collapse (tail)", res_dom, "tail_coverage"),
        ("Domain collapse (div)", res_dom, "local_diversity"),
        ("Length collapse", res_len, "length_distribution"),
    ]
    all_sens_ok = True
    for label, res, target_stat in checks:
        p_target = _stat_p(res, target_stat)
        ok = p_target <= 0.01
        all_sens_ok = all_sens_ok and ok
        print(
            f"  {label:<18} -> target={target_stat:<22} p={p_target:.4f} "
            f"(p_global={res.p_global:.4f}) [{'PASS' if ok else 'FAIL'}]"
        )
    print()

    # 3. Optional empirical G_0 baseline diagnostic (never asserted to fail)
    if args.eval_g0:
        x_pub = [r["problem"] for r in json.loads((DATA_DIR / "x_test_public.json").read_text(encoding="utf-8"))]
        print(f"=== Diagnostic: Immutable Baseline G_0 (scripts/g0_baseline.py, n_synth={args.n_synth} vs X_test_public) ===")
        x_g0, _ = sample_isolated(
            gen_path=ROOT / "scripts" / "g0_baseline.py",
            n=args.n_synth,
            base_seed=5000,
            max_workers=args.max_workers,
        )
        res_g0 = run_suite_permutation_test(
            build_foundation_suite(embed_fn=cached_embed), x_g0, x_pub, x_dev, n_perms=args.n_perms, seed=42
        )
        print(f"  p_global = {res_g0.p_global:.4f}")
        for s in res_g0.stats:
            print(f"    {s['name']:<24} stat={s['observed']:<10.5f} p={s['p_value']:.4f}")
        print()

    if not (null_ok and all_sens_ok):
        sys.exit(1)
    print("All pre-flight audits PASSED.")


if __name__ == "__main__":
    main()
