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


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

    rows = fetch_all_rows()
    print(f"Fetched {len(rows)} rows from perplexity-ai/draco")

    rng = random.Random(42)
    indices = list(range(len(rows)))
    rng.shuffle(indices)

    half = len(rows) // 2
    dev_rows = [rows[i] for i in indices[:half]]
    test_rows = [rows[i] for i in indices[half:]]

    train_half = len(dev_rows) // 2
    x_train = dev_rows[:train_half]
    x_val = dev_rows[train_half:]

    for name, data in [
        ("draco_test_locked.json", test_rows),
        ("x_train.json", x_train),
        ("x_val.json", x_val),
    ]:
        out = DATA_DIR / name
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {len(data)} rows -> {out}")

    # Copy x_train.json and official HF dataset card into workspace/ (read-only)
    write_readonly(
        WORKSPACE_DIR / "x_train.json",
        json.dumps(x_train, indent=2, ensure_ascii=False),
    )
    with urllib.request.urlopen(README_URL, timeout=60) as resp:
        readme_text = resp.read().decode("utf-8")
    write_readonly(WORKSPACE_DIR / "dataset_spec.md", readme_text)
    print(f"Populated read-only x_train.json and dataset_spec.md in {WORKSPACE_DIR}")


if __name__ == "__main__":
    main()
