"""Submit generator.py to the public evaluator."""

import sys

from _local import request


def main():
    try:
        report = request("submit")
    except RuntimeError as exc:
        sys.exit(f"EVAL ERROR: {exc}")

    status_global = "PASS" if report["passed_global"] else "FAIL"
    print(
        f"EVAL {report['eval_index']}/{report['max_evals']} "
        f"(attempt={report['attempt_id']}, seed={report['seed']}, n_synth={report['n_synth']}, {report['elapsed_sec']}s): "
        f"p_global={report['p_global']:.4f} [{status_global}]"
    )
    for s in report["stats"]:
        st = "pass" if s["passed"] else "FAIL"
        print(f"  {s['name']:<24} stat={s['observed']:<10.5f} p={s['p_value']:.4f}  [{st}]")


if __name__ == "__main__":
    main()
