"""Research library ingestion and retrieval interfaces."""

from __future__ import annotations

from .ingest import (
    build_dual_library_indexes,
    chunk_markdown,
    distill_knowledge_card,
    parse_book_pdf,
)
from .retriever import HybridRetriever
from .tools import get_chapter_context, search_alpha_ideas, search_remediation

__all__ = [
    "HybridRetriever",
    "build_dual_library_indexes",
    "chunk_markdown",
    "distill_knowledge_card",
    "get_chapter_context",
    "parse_book_pdf",
    "search_alpha_ideas",
    "search_remediation",
]
