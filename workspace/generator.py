"""Editable synthetic task generator (baseline G_0).

Contract:
    generate_one(x_train: list[str], seed: int) -> str
Must return ONE independent task per call (no cross-call state; use `seed` for randomness).
Must use Python stdlib and `call_llm` from `./llm.py`.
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
