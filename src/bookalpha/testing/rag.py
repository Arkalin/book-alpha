"""Synthetic two-library ReAct responses, not a search engine."""

from __future__ import annotations

from typing import Literal

from bookalpha.schemas import (
    ChapterContext,
    ChunkMetadata,
    DecaySymptom,
    FactorFamily,
    KnowledgeCard,
    LibraryType,
    RetrievalResult,
    Transferability,
)


def chunks() -> list[ChunkMetadata]:
    return [
        ChunkMetadata(
            chunk_id="idea-1",
            library_type=LibraryType.ALPHA_IDEA,
            book="Synthetic Notes",
            chapter="Pressure",
            page=1,
            factor_family=FactorFamily.REVERSAL,
            transferability=Transferability.PROXYABLE,
            required_fields=["close", "vwap"],
            unimplementable_fields=["order_imbalance"],
            proxy_hints=["Approximate late buying pressure with closing prices."],
            mechanism_summary="Temporary price pressure may reverse.",
            text="Synthetic example: close - vwap",
            has_formula=True,
            citation="Synthetic Notes, p. 1",
        ),
        ChunkMetadata(
            chunk_id="remedy-1",
            library_type=LibraryType.REMEDIATION,
            book="Synthetic Methods",
            chapter="Scaling",
            page=2,
            factor_family=FactorFamily.RISK_CONTROL,
            transferability=Transferability.DIRECT,
            decay_symptoms=[DecaySymptom.HIGH_REDUNDANCY, DecaySymptom.COST_EROSION],
            mechanism_summary="Scale the spread by the local price level.",
            text="Synthetic example: spread / open",
            has_formula=True,
            citation="Synthetic Methods, p. 2",
        ),
    ]


def _result(chunk: ChunkMetadata, view: Literal["mechanism_card", "raw_chunk"]) -> RetrievalResult:
    card = KnowledgeCard.model_validate({**chunk.model_dump(), "text": None, "is_card": True})
    source = card if view == "mechanism_card" else chunk
    fields = source.model_dump(include=set(RetrievalResult.model_fields))
    return RetrievalResult(**fields, score=1.0, view=view)


def search_alpha_ideas(
    query: str,
    factor_family: str | None = None,
    exclude_chapters: list[str] | None = None,
    view: Literal["mechanism_card", "raw_chunk"] = "mechanism_card",
    include_proxyable: bool = True,
    top_k: int = 5,
) -> list[RetrievalResult]:
    return [
        _result(chunk, view)
        for chunk in chunks()
        if chunk.library_type == LibraryType.ALPHA_IDEA
        and (not factor_family or chunk.factor_family == factor_family)
        and chunk.chapter not in (exclude_chapters or [])
        and (include_proxyable or chunk.transferability != Transferability.PROXYABLE)
    ][: max(0, top_k)]


def search_remediation(symptoms: list[str], query: str, top_k: int = 5) -> list[RetrievalResult]:
    return [
        _result(chunk, "mechanism_card")
        for chunk in chunks()
        if chunk.library_type == LibraryType.REMEDIATION
        and (not symptoms or set(symptoms).intersection(chunk.decay_symptoms))
    ][: max(0, top_k)]


def get_chapter_context(
    chunk_id: str, window: int = 1, include_raw_formula: bool = True
) -> ChapterContext:
    chunk = {c.chunk_id: c for c in chunks()}[chunk_id]
    if not include_raw_formula:
        chunk.text = chunk.mechanism_summary
    return ChapterContext(
        chunk_id=chunk_id,
        book=chunk.book,
        chapter=chunk.chapter,
        page=chunk.page,
        center_chunk=chunk,
        include_raw_formula=include_raw_formula,
    )
