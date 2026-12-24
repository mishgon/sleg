#!/usr/bin/env python3
"""Download perplexity-ai/draco, create deterministic splits, and populate workspace/."""

import json
import os
import random
import stat
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WORKSPACE_DIR = ROOT / "workspace"

DATASET_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=perplexity-ai/draco&config=default&split=test&offset={offset}&length={length}"
)
README_URL = "https://huggingface.co/datasets/perplexity-ai/draco/raw/main/README.md"


def fetch_all_rows():
    rows = []
    offset = 0
    batch = 100
    while True:
        url = DATASET_URL.format(offset=offset, length=batch)
        with urllib.request.urlopen(url, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        chunk = [item["row"] for item in payload.get("rows", [])]
        if not chunk:
            break
        rows.extend(chunk)
        offset += len(chunk)
        if len(chunk) < batch:
            break
    return rows


def write_readonly(path: Path, content: str):
    if path.exists():
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    path.write_text(content, encoding="utf-8")
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def stratified_kaggle_split(rows, seed: int = 42):
    """Deterministically split rows into domain-stratified 50% dev / 25% public / 25% private."""
    rng = random.Random(seed)
    by_domain = {}
    for row in rows:
        by_domain.setdefault(row.get("domain", ""), []).append(row)

    ordered = []
    for domain in sorted(by_domain):
        bucket = list(by_domain[domain])
        rng.shuffle(bucket)
        ordered.extend(bucket)

    quarters = [[], [], [], []]
    for i, row in enumerate(ordered):
        quarters[i % 4].append(row)

    x_dev = quarters[0] + quarters[1]
    x_test_public = quarters[2]
    x_test_private = quarters[3]
    for split in (x_dev, x_test_public, x_test_private):
        rng.shuffle(split)
    return x_dev, x_test_public, x_test_private


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

    rows = fetch_all_rows()
    print(f"Fetched {len(rows)} rows from perplexity-ai/draco")

    x_dev, x_test_public, x_test_private = stratified_kaggle_split(rows, seed=42)

    for name, data in [
        ("x_dev.json", x_dev),
        ("x_test_public.json", x_test_public),
        ("x_test_private.json", x_test_private),
    ]:
        out = DATA_DIR / name
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {len(data)} rows -> {out}")

    # Copy query-only x_dev.json (excluding grading rubrics) and official HF dataset card into workspace/ (read-only)
    x_dev_public = [
        {"id": row["id"], "domain": row["domain"], "problem": row["problem"]}
        for row in x_dev
    ]
    write_readonly(
        WORKSPACE_DIR / "x_dev.json",
        json.dumps(x_dev_public, indent=2, ensure_ascii=False),
    )
    with urllib.request.urlopen(README_URL, timeout=60) as resp:
        readme_text = resp.read().decode("utf-8")
    write_readonly(WORKSPACE_DIR / "dataset_spec.md", readme_text)
    print(f"Populated read-only query-only x_dev.json and dataset_spec.md in {WORKSPACE_DIR}")


if __name__ == "__main__":
    main()
