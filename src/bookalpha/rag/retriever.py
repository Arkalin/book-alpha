"""Interface for hybrid retrieval across research libraries."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bookalpha.config import RAGConfig
    from bookalpha.schemas import ChapterContext, LibraryType, RetrievalResult


class HybridRetriever:
    def __init__(self, config: RAGConfig) -> None:
        self.config = config

    def search(
        self, query: str, *, library_type: LibraryType, top_k: int = 5
    ) -> list[RetrievalResult]:
        raise NotImplementedError(
            "bookalpha.rag.retriever.HybridRetriever.search is not implemented yet "
            "(planned for M2)."
        )

    def get_context(
        self, chunk_id: str, *, window: int = 1, include_raw_formula: bool = True
    ) -> ChapterContext:
        raise NotImplementedError(
            "bookalpha.rag.retriever.HybridRetriever.get_context is not implemented yet "
            "(planned for M2)."
        )
