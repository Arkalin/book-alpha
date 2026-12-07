"""Interface for creating role-specific LLM clients."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from bookalpha.config import LLMConfig


def create_llm_client(config: LLMConfig, *, role: str) -> Any:
    raise NotImplementedError(
        "bookalpha.utils.llm.create_llm_client is not implemented yet (planned for M4)."
    )
