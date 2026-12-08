"""Experiment-scoped alternatives to the standalone retrieval tools."""

from __future__ import annotations

from typing import Literal

from bookalpha.config import LLMConfig, RAGConfig
from bookalpha.schemas import ChapterContext, LibraryType, RetrievalResult

from . import providers, retriever


class RetrievalTools:
    def __init__(self, rag: RAGConfig, llm: LLMConfig) -> None:
        self.retriever = retriever.HybridRetriever(rag)
        self.llm = llm

    def search_alpha_ideas(
        self,
        query: str,
        factor_family: str | None = None,
        exclude_chapters: list[str] | None = None,
        view: Literal["mechanism_card", "raw_chunk"] | None = None,
        include_proxyable: bool | None = None,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        with providers.use_llm_config(self.llm):
            return self.retriever.search(
                query,
                library_type=LibraryType.ALPHA_IDEA,
                factor_family=factor_family,
                exclude_chapters=exclude_chapters,
                view=view,
                include_proxyable=include_proxyable,
                top_k=self.retriever.config.retrieval.top_k if top_k is None else top_k,
            )

    def search_remediation(
        self, symptoms: list[str], query: str, top_k: int | None = None
    ) -> list[RetrievalResult]:
        with providers.use_llm_config(self.llm):
            return self.retriever.search(
                query,
                library_type=LibraryType.REMEDIATION,
                symptoms=symptoms,
                view="mechanism_card",
                top_k=self.retriever.config.retrieval.top_k if top_k is None else top_k,
            )

    def get_chapter_context(
        self, chunk_id: str, window: int = 1, include_raw_formula: bool = True
    ) -> ChapterContext:
        with providers.use_llm_config(self.llm):
            return self.retriever.get_context(
                chunk_id, window=window, include_raw_formula=include_raw_formula
            )
