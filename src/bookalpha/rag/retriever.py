"""Hybrid retrieval, transferability quotas, and chapter-local source lookup."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from bookalpha.config import LLMConfig, RAGConfig
from bookalpha.schemas import ChapterContext, ChunkMetadata, LibraryType, RetrievalResult

from . import providers
from .index import IndexLayout, LibraryIndex, card_document


@lru_cache(maxsize=4)
def _cached_index(path: Path, inode: int, mtime: int) -> LibraryIndex:
    return LibraryIndex(path)


def _chapter_key(chunk: ChunkMetadata) -> tuple[str, str] | tuple[str, str, int]:
    location = chunk.epub_location
    if location is not None:
        return location.source_path, location.member, location.section
    return chunk.book, chunk.chapter


class HybridRetriever:
    """Pass the resolved experiment RAG and LLM configs when injecting the three ReAct tools."""

    def __init__(
        self, config: RAGConfig, llm: LLMConfig | None = None, *, index_version: str | None = None
    ) -> None:
        self.config = config
        self.llm = llm
        self.layout = IndexLayout(config)
        self._pinned = None if index_version is None else self.layout.archives(index_version)
        if self._pinned is not None:
            for path in self._pinned.values():
                if not path.is_file():
                    raise FileNotFoundError(f"Pinned RAG index archive is unavailable: {path}")

    def _archives(self) -> dict[LibraryType, Path]:
        if self._pinned is not None:
            return self._pinned
        return self.layout.published()

    def _library(self, path: Path) -> LibraryIndex:
        stat = path.stat()
        return _cached_index(path, stat.st_ino, stat.st_mtime_ns)

    def chunk_libraries(self) -> dict[str, LibraryType]:
        """Restore attribution from the archives identified by the run's persisted pin."""
        return {
            chunk.chunk_id: library
            for library, path in self._archives().items()
            for chunk in self._library(path).chunks
        }

    def search(
        self,
        query: str,
        *,
        library_type: LibraryType,
        top_k: int = 5,
        factor_family: str | None = None,
        exclude_chapters: list[str] | None = None,
        symptoms: list[str] | None = None,
        include_proxyable: bool | None = None,
        view: Literal["mechanism_card", "raw_chunk"] | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            return []
        cfg = self.config.retrieval
        if view is None:
            if cfg.default_view not in {"mechanism_card", "raw_chunk"}:
                raise ValueError(f"Unknown view {cfg.default_view}")
            view = "raw_chunk" if cfg.default_view == "raw_chunk" else "mechanism_card"
        if include_proxyable is None:
            include_proxyable = cfg.include_proxyable
        db = self._library(self._archives()[library_type])
        excluded = set(exclude_chapters or [])
        wanted = set(symptoms or [])
        eligible = {
            i
            for i, card in enumerate(db.cards)
            if card.chapter not in excluded
            and (not factor_family or card.factor_family == factor_family)
            and (not wanted or wanted.intersection(card.decay_symptoms))
            and (include_proxyable or card.transferability != "proxyable")
            and (not cfg.filter_non_transferable or card.transferability != "non_transferable")
        }
        if not eligible:
            return []
        query = query.strip() or " ".join(symptoms or [])
        if not query:
            raise ValueError("Provide a search query or decay symptom")
        llm = self.llm or providers.settings()
        indices = db.candidates(
            query, eligible, max(cfg.rerank_candidates, top_k), cfg.rrf_k, llm.embedding
        )
        scores = providers.rerank(query, [card_document(db.cards[i]) for i in indices], llm.rerank)
        scored = {
            i: score * (cfg.formula_list_downweight if db.cards[i].is_formula_list else 1)
            for i, score in zip(indices, scores, strict=True)
        }
        ranked = sorted(indices, key=lambda i: -scored[i])

        direct = int(top_k * cfg.direct_quota / cfg.top_k + 0.5)
        chosen = set()
        for tier, quota in (("direct", direct), ("proxyable", top_k - direct)):
            chosen.update([i for i in ranked if db.cards[i].transferability == tier][:quota])
        chosen.update([i for i in ranked if i not in chosen][: top_k - len(chosen)])

        results = []
        for i in ranked:
            if i not in chosen:
                continue
            card = db.cards[i]
            source = card if view == "mechanism_card" else db.chunks[i]
            fields = source.model_dump(include=set(RetrievalResult.model_fields))
            metadata = card.model_dump(
                include={
                    "required_fields",
                    "unimplementable_fields",
                    "applicable_regimes",
                    "failure_modes",
                }
            )
            results.append(RetrievalResult(**fields, score=scored[i], view=view, metadata=metadata))
        return results

    def get_context(
        self, chunk_id: str, *, window: int = 1, include_raw_formula: bool = True
    ) -> ChapterContext:
        if window < 0:
            raise ValueError("window must be nonnegative")

        def display(chunk: ChunkMetadata) -> ChunkMetadata:
            result = chunk.model_copy(deep=True)
            if not include_raw_formula:
                result.text = result.mechanism_summary
            return result

        for path in self._archives().values():
            db = self._library(path)
            if chunk_id in db.positions:
                break
        else:
            raise KeyError(chunk_id)
        i = db.positions[chunk_id]
        center = db.chunks[i]
        source_positions = getattr(db, "source_positions", ())

        def neighbors(step: int) -> list[ChunkMetadata]:
            found = []
            for distance in range(1, window + 1):
                j = i + distance * step
                if not 0 <= j < len(db.chunks):
                    break
                other = db.chunks[j]
                if _chapter_key(other) != _chapter_key(center):
                    break
                if source_positions:
                    source, ordinal = source_positions[i]
                    if source_positions[j] != (source, ordinal + distance * step):
                        break
                found.append(display(other))
            return found if step > 0 else list(reversed(found))

        return ChapterContext(
            chunk_id=chunk_id,
            book=center.book,
            chapter=center.chapter,
            page=center.page,
            center_chunk=display(center),
            previous_chunks=neighbors(-1),
            next_chunks=neighbors(1),
            include_raw_formula=include_raw_formula,
        )

    def search_alpha_ideas(
        self,
        query: str,
        factor_family: str | None = None,
        exclude_chapters: list[str] | None = None,
        view: Literal["mechanism_card", "raw_chunk"] | None = None,
        include_proxyable: bool | None = None,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        return self.search(
            query,
            library_type=LibraryType.ALPHA_IDEA,
            top_k=self.config.retrieval.top_k if top_k is None else top_k,
            factor_family=factor_family,
            exclude_chapters=exclude_chapters,
            view=view,
            include_proxyable=include_proxyable,
        )

    def search_remediation(
        self, symptoms: list[str], query: str, top_k: int | None = None
    ) -> list[RetrievalResult]:
        return self.search(
            query,
            library_type=LibraryType.REMEDIATION,
            symptoms=symptoms,
            top_k=self.config.retrieval.top_k if top_k is None else top_k,
            view="mechanism_card",
        )

    def get_chapter_context(
        self, chunk_id: str, window: int = 1, include_raw_formula: bool = True
    ) -> ChapterContext:
        return self.get_context(chunk_id, window=window, include_raw_formula=include_raw_formula)
