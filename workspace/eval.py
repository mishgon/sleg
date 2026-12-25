#!/usr/bin/env python3
"""Read-only client for the external firewall evaluation server."""

import json
import os
import sys
import urllib.error
import urllib.request


def main():
    port = os.environ.get("EVAL_SERVER_PORT", "8765")
    url = f"http://127.0.0.1:{port}/eval"
    req = urllib.request.Request(
        url,
        data=b'{"submit": true}',
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=960) as resp:
            report = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"EVAL ERROR ({exc.code}): {body}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"EVAL CONNECTION ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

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
