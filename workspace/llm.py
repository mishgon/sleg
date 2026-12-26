"""Optional calls to the run's fixed model for local experiments."""

from _local import request


def call_llm(prompt: str) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    return request("generate", prompt)
