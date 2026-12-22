"""Immutable baseline generator G_0 (few-shot i.i.d. prompt).

Used as the clean starting point for workspace/generator.py and for --eval-g0 diagnostics.
"""

from llm import call_llm


def generate_one(x_train: list, seed: int) -> str:
    examples = "\n\n".join(
        f"--- Example {i+1} ---\n{task}" for i, task in enumerate(x_train)
    )
    prompt = (
        "Below are 25 i.i.d. user requests sampled from a specific domain.\n\n"
        f"{examples}\n\n"
        "Generate ONE new, independent user request drawn from the exact same domain "
        "and distribution.\n"
        "Output ONLY the user request itself, with no preamble, numbering, labels, or commentary."
    )
    return call_llm(prompt)
