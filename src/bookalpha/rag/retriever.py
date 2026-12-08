"""Hybrid retrieval, transferability quotas, and chapter-local source lookup."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from bookalpha.config import RAGConfig
from bookalpha.schemas import ChapterContext, ChunkMetadata, LibraryType, RetrievalResult

from . import providers
from .index import LibraryIndex, card_document, index_path


@lru_cache(maxsize=4)
def _cached_index(path: Path, inode: int, mtime: int) -> LibraryIndex:
    return LibraryIndex(path)


class HybridRetriever:
    def __init__(self, config: RAGConfig) -> None:
        self.config = config

    def _library(self, library: LibraryType) -> LibraryIndex:
        path = index_path(self.config, library).resolve()
        stat = path.stat()
        return _cached_index(path, stat.st_ino, stat.st_mtime_ns)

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
        db = self._library(library_type)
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
        indices = db.candidates(query, eligible, max(cfg.rerank_candidates, top_k), cfg.rrf_k)
        scores = providers.rerank(query, [card_document(db.cards[i]) for i in indices])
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

        for library in LibraryType:
            db = self._library(library)
            if chunk_id in db.positions:
                break
        else:
            raise KeyError(chunk_id)
        i = db.positions[chunk_id]
        center = db.chunks[i]

        def neighbors(step: int) -> list[ChunkMetadata]:
            found = []
            for distance in range(1, window + 1):
                j = i + distance * step
                if not 0 <= j < len(db.chunks):
                    break
                other = db.chunks[j]
                if (other.book, other.chapter) != (center.book, center.chapter):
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
