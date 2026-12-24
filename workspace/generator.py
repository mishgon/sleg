"""Immutable baseline generator G_0 (few-shot i.i.d. prompt).

Used as the clean starting point for workspace/generator.py and for --eval-g0 diagnostics.
"""

import json
import random
from pathlib import Path

from llm import call_llm

_X_DEV = [
    row["problem"]
    for row in json.loads((Path(__file__).resolve().parent / "x_dev.json").read_text(encoding="utf-8"))
]


def generate_one(seed: int) -> str:
    rng = random.Random(seed)
    sample = rng.sample(_X_DEV, min(25, len(_X_DEV)))
    examples = "\n\n".join(
        f"--- Example {i+1} ---\n{task}" for i, task in enumerate(sample)
    )
    prompt = (
        f"Below are {len(sample)} i.i.d. user requests sampled from the DRACO dataset.\n\n"
        f"{examples}\n\n"
        "Generate ONE new, independent user request drawn from the exact same dataset "
        "and distribution.\n"
        "Output ONLY the user request itself, with no preamble, numbering, labels, or commentary."
    )
    return call_llm(prompt)
