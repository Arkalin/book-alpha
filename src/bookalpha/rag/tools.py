"""ReAct tool interfaces for research retrieval."""

from __future__ import annotations

from typing import Any, Literal


def search_alpha_ideas(
    query: str,
    factor_family: str | None = None,
    exclude_chapters: list[str] | None = None,
    view: Literal["mechanism_card", "raw_chunk"] = "mechanism_card",
    include_proxyable: bool = True,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    raise NotImplementedError(
        "bookalpha.rag.tools.search_alpha_ideas is not implemented yet (planned for M2)."
    )


def search_remediation(
    symptoms: list[str], query: str, top_k: int = 5
) -> list[dict[str, Any]]:
    raise NotImplementedError(
        "bookalpha.rag.tools.search_remediation is not implemented yet (planned for M2)."
    )


def get_chapter_context(
    chunk_id: str, window: int = 1, include_raw_formula: bool = True
) -> dict[str, Any]:
    raise NotImplementedError(
        "bookalpha.rag.tools.get_chapter_context is not implemented yet (planned for M2)."
    )
