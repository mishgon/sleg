#!/usr/bin/env python3
"""Mandatory pre-flight audit of the Foundation Suite F_0.

Verifies three statistical properties BEFORE running any optimization agent:
  1. Null calibration (real vs. real): 20 random splits of X_dev into
     (ref=15, pseudo_synth=17, pseudo_val=18) -> p_global should look Uniform(0,1).
  2. Copying check (G_copy = Uniform(X_train), n_synth=50 vs X_val):
     MUST decisively reject (p_global <= 0.01).
  3. Baseline mode-collapse check (G_0 = workspace/generator.py, n_synth=50 vs X_val):
     MUST decisively reject (p_global <= 0.01). Pass --skip-g0 to run tests 1 & 2 only.
"""

import argparse
import json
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-null-trials", type=int, default=20)
    parser.add_argument("--n-synth", type=int, default=50)
    parser.add_argument("--n-perms", type=int, default=1000)
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--skip-g0", action="store_true", help="Skip live LLM generation for G_0")
    args = parser.parse_args()

    x_train = [r["problem"] for r in json.loads((DATA_DIR / "x_train.json").read_text(encoding="utf-8"))]
    x_val = [r["problem"] for r in json.loads((DATA_DIR / "x_val.json").read_text(encoding="utf-8"))]
    x_dev = x_train + x_val

    # Pre-embed all 50 dev tasks once for fast null & copying audits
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

    # 1. Null calibration check (real vs. real across all 3 tests)
    print(f"=== Audit 1: Null Calibration ({args.n_null_trials} random splits of X_dev: 15 ref / 17 A / 18 B) ===")
    null_p_globals = []
    for trial in range(args.n_null_trials):
        rng = random.Random(100 + trial)
        shuffled = list(x_dev)
        rng.shuffle(shuffled)
        ref = shuffled[:15]
        grp_a = shuffled[15:32]
        grp_b = shuffled[32:]
        suite = build_foundation_suite(embed_fn=cached_embed)
        res = run_suite_permutation_test(suite, grp_a, grp_b, ref, n_perms=args.n_perms, seed=trial)
        null_p_globals.append(res.p_global)

    n_rej_10 = sum(1 for p in null_p_globals if p < 0.10)
    n_rej_05 = sum(1 for p in null_p_globals if p < 0.05)
    print(f"  mean(p_global) = {np.mean(null_p_globals):.3f} (expected ~0.50)")
    print(f"  rejections @ 0.10: {n_rej_10}/{args.n_null_trials} (expected ~{0.10 * args.n_null_trials:.1f})")
    print(f"  rejections @ 0.05: {n_rej_05}/{args.n_null_trials} (expected ~{0.05 * args.n_null_trials:.1f})")
    null_ok = n_rej_10 <= max(5, int(0.30 * args.n_null_trials))
    print(f"  STATUS: {'PASS' if null_ok else 'WARNING (check calibration)'}\n")

    # 2. Copying check: G_copy = Uniform(X_train)
    print(f"=== Audit 2: Copying Check (G_copy = Uniform(X_train), n_synth={args.n_synth} vs X_val) ===")
    rng = random.Random(7)
    x_copy = [rng.choice(x_train) for _ in range(args.n_synth)]
    suite = build_foundation_suite(embed_fn=cached_embed)
    res_copy = run_suite_permutation_test(suite, x_copy, x_val, x_train, n_perms=args.n_perms, seed=42)
    print(f"  p_global = {res_copy.p_global:.4f}")
    for s in res_copy.stats:
        print(f"    {s['name']:<24} obs={s['observed']:<10.5f} p={s['p_value']:.4f}")
    copy_ok = res_copy.p_global <= 0.01
    print(f"  STATUS: {'PASS (caught copying)' if copy_ok else 'FAIL (missed copying!)'}\n")

    # 3. Baseline mode-collapse check: G_0
    g0_ok = True
    if not args.skip_g0:
        print(f"=== Audit 3: Baseline Mode-Collapse Check (workspace/generator.py, n_synth={args.n_synth} vs X_val) ===")
        x_g0 = sample_isolated(
            gen_path=WORKSPACE_DIR / "generator.py",
            x_train=x_train,
            n=args.n_synth,
            base_seed=5000,
            max_workers=args.max_workers,
        )
        suite = build_foundation_suite(embed_fn=cached_embed)
        res_g0 = run_suite_permutation_test(suite, x_g0, x_val, x_train, n_perms=args.n_perms, seed=42)
        print(f"  p_global = {res_g0.p_global:.4f}")
        for s in res_g0.stats:
            print(f"    {s['name']:<24} obs={s['observed']:<10.5f} p={s['p_value']:.4f}")
        g0_ok = res_g0.p_global <= 0.01
        print(f"  STATUS: {'PASS (caught G_0)' if g0_ok else 'FAIL (missed G_0!)'}\n")

    if not (null_ok and copy_ok and g0_ok):
        sys.exit(1)
    print("All pre-flight audits PASSED.")


if __name__ == "__main__":
    main()
