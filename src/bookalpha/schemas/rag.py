"""Contracts for indexed sources, mechanism cards, and retrieval results."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import DecaySymptom, FactorFamily, LibraryType, Transferability


class EpubLocation(BaseModel):
    """Start of a passage in the static text extracted from one EPUB spine member."""

    model_config = ConfigDict(extra="forbid")

    source_path: str
    member: str
    section: int = Field(ge=1)
    block: int = Field(ge=1)
    character: int = Field(ge=1)

    def label(self) -> str:
        return f"EPUB {self.source_path}!/{self.member}, block {self.block}, char {self.character}"


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    library_type: LibraryType
    book: str
    chapter: str
    page: int | None = Field(ge=1)
    epub_location: EpubLocation | None = None
    factor_family: FactorFamily
    required_fields: list[str] = Field(default_factory=list)
    unimplementable_fields: list[str] = Field(default_factory=list)
    transferability: Transferability
    proxy_hints: list[str] = Field(default_factory=list)
    decay_symptoms: list[DecaySymptom] = Field(default_factory=list)
    has_formula: bool = False
    is_formula_list: bool = False
    is_card: bool = False
    mechanism_summary: str
    text: str
    citation: str | None = None


class KnowledgeCard(BaseModel):
    """Distilled mechanism and optional raw text from the cited source chunk."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    library_type: LibraryType
    book: str
    chapter: str
    page: int | None = Field(ge=1)
    epub_location: EpubLocation | None = None
    factor_family: FactorFamily
    transferability: Transferability
    required_fields: list[str] = Field(default_factory=list)
    unimplementable_fields: list[str] = Field(default_factory=list)
    proxy_hints: list[str] = Field(default_factory=list)
    decay_symptoms: list[DecaySymptom] = Field(default_factory=list)
    has_formula: bool = False
    is_formula_list: bool = False
    is_card: bool = True
    mechanism_summary: str
    applicable_regimes: list[str] = Field(default_factory=list)
    failure_modes: list[str] = Field(default_factory=list)
    text: str | None = None
    citation: str | None = None


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    library_type: LibraryType
    book: str
    chapter: str
    page: int | None = Field(ge=1)
    epub_location: EpubLocation | None = None
    citation: str | None = None
    score: float
    transferability: Transferability
    factor_family: FactorFamily
    mechanism_summary: str
    proxy_hints: list[str]
    decay_symptoms: list[DecaySymptom]
    text: str | None = None
    is_formula_list: bool = False
    is_card: bool = False
    view: Literal["mechanism_card", "raw_chunk"] = "mechanism_card"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_view(self) -> RetrievalResult:
        if self.view == "mechanism_card" and self.text is not None:
            raise ValueError("mechanism_card must not expose raw text")
        if self.view == "raw_chunk" and not (self.text and self.text.strip()):
            raise ValueError("raw_chunk requires source text")
        return self


class ChapterContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    book: str
    chapter: str
    page: int | None = Field(ge=1)
    center_chunk: ChunkMetadata
    previous_chunks: list[ChunkMetadata] = Field(default_factory=list)
    next_chunks: list[ChunkMetadata] = Field(default_factory=list)
    include_raw_formula: bool = True
