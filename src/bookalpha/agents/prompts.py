"""Interface for retrieving versioned agent prompts."""

from __future__ import annotations


def get_role_prompt(role: str, *, version: str = "v1") -> str:
    raise NotImplementedError(
        "bookalpha.agents.prompts.get_role_prompt is not implemented yet (planned for M4)."
    )
