"""ReAct tool interfaces for research retrieval."""

from __future__ import annotations

import os
from typing import Literal

from bookalpha.config import load_rag_config
from bookalpha.schemas import ChapterContext, LibraryType, RetrievalResult

from .retriever import HybridRetriever


def _retriever() -> HybridRetriever:
    return HybridRetriever(load_rag_config(os.getenv("BOOKALPHA_RAG_CONFIG", "configs/rag.yaml")))


def search_alpha_ideas(
    query: str,
    factor_family: str | None = None,
    exclude_chapters: list[str] | None = None,
    view: Literal["mechanism_card", "raw_chunk"] = "mechanism_card",
    include_proxyable: bool = True,
    top_k: int = 5,
) -> list[RetrievalResult]:
    return _retriever().search(
        query,
        library_type=LibraryType.ALPHA_IDEA,
        top_k=top_k,
        factor_family=factor_family,
        exclude_chapters=exclude_chapters,
        view=view,
        include_proxyable=include_proxyable,
    )


def search_remediation(symptoms: list[str], query: str, top_k: int = 5) -> list[RetrievalResult]:
    return _retriever().search(
        query,
        library_type=LibraryType.REMEDIATION,
        symptoms=symptoms,
        top_k=top_k,
        view="mechanism_card",
    )


def get_chapter_context(
    chunk_id: str, window: int = 1, include_raw_formula: bool = True
) -> ChapterContext:
    return _retriever().get_context(
        chunk_id, window=window, include_raw_formula=include_raw_formula
    )
