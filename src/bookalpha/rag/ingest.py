"""Interfaces for parsing, distilling, and indexing research books."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from bookalpha.config import RAGConfig
    from bookalpha.schemas import ChunkMetadata, KnowledgeCard, LibraryType


def parse_book_pdf(source_path: str | Path, *, backend: str = "docling") -> str:
    raise NotImplementedError(
        "bookalpha.rag.ingest.parse_book_pdf is not implemented yet (planned for M2)."
    )


def chunk_markdown(
    markdown: str, *, book: str, library_type: LibraryType, config: RAGConfig
) -> list[ChunkMetadata]:
    raise NotImplementedError(
        "bookalpha.rag.ingest.chunk_markdown is not implemented yet (planned for M2)."
    )


def distill_knowledge_card(chunk: ChunkMetadata, config: RAGConfig) -> KnowledgeCard:
    raise NotImplementedError(
        "bookalpha.rag.ingest.distill_knowledge_card is not implemented yet (planned for M2)."
    )


def build_dual_library_indexes(config: RAGConfig) -> dict[str, Path]:
    raise NotImplementedError(
        "bookalpha.rag.ingest.build_dual_library_indexes is not implemented yet (planned for M2)."
    )
