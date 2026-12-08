"""Parse research sources, distill mechanism cards and publish dual-library indexes."""

from __future__ import annotations

import hashlib
import logging
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

from bookalpha.config import LLMConfig, RAGConfig
from bookalpha.schemas import ChunkMetadata, KnowledgeCard, LibraryType

from . import providers
from .index import index_path, write_index
from .parsing import parse_book_pdf as parse_book_pdf
from .parsing import passages


def _card(
    text: str,
    *,
    book: str,
    chapter: str,
    page: int,
    library_type: LibraryType,
    chunk_id: str,
    citation: str | None,
    llm: LLMConfig,
) -> KnowledgeCard:
    source = dict(book=book, chapter=chapter, page=page, library_type=library_type)
    tags = providers.annotate(text, source, llm)
    return KnowledgeCard.model_validate(
        {**source, **tags.model_dump(), "chunk_id": chunk_id, "citation": citation}
    )


def distill_knowledge_card(chunk: ChunkMetadata, config: RAGConfig) -> KnowledgeCard:
    return _card(
        chunk.text,
        book=chunk.book,
        chapter=chunk.chapter,
        page=chunk.page,
        library_type=chunk.library_type,
        chunk_id=chunk.chunk_id,
        citation=chunk.citation,
        llm=providers.settings(),
    )


def _records(
    markdown: str, book: str, library_type: LibraryType, config: RAGConfig, llm: LLMConfig
) -> Iterator[tuple[ChunkMetadata, KnowledgeCard]]:
    occurrences: Counter[str] = Counter()
    for chapter, page, text in passages(markdown, config.chunking):
        # A stored citation must never silently resolve to replacement text after a rebuild.
        identity = "\0".join([library_type.value, book, chapter, str(page), text])
        digest = hashlib.sha256(identity.encode()).hexdigest()[:24]
        occurrences[digest] += 1
        card = _card(
            text,
            book=book,
            chapter=chapter,
            page=page,
            library_type=library_type,
            chunk_id=f"{digest}-{occurrences[digest]}",
            llm=llm,
            citation=f"{book}, {chapter}, p. {page}",
        )
        raw = card.model_dump(exclude={"applicable_regimes", "failure_modes", "text", "is_card"})
        yield ChunkMetadata(**raw, text=text), card


def chunk_markdown(
    markdown: str, *, book: str, library_type: LibraryType, config: RAGConfig
) -> list[ChunkMetadata]:
    return [
        chunk for chunk, _ in _records(markdown, book, library_type, config, providers.settings())
    ]


def _read_pdf(path: Path, config: RAGConfig) -> str:
    for backend in dict.fromkeys((config.parser.backend, config.parser.fallback_backend)):
        try:
            text = parse_book_pdf(path, backend=backend)
            if not any(passages(text, config.chunking)):
                raise ValueError("Parser returned no passages")
            return text
        except Exception as exc:
            logging.getLogger(__name__).warning("%s failed on %s: %s", backend, path, exc)
            last_error = exc
    raise RuntimeError(f"Could not parse {path} with configured PDF parsers") from last_error


def _library_records(
    config: RAGConfig, library: LibraryType, llm: LLMConfig
) -> Iterator[tuple[ChunkMetadata, KnowledgeCard]]:
    root = Path(getattr(config.libraries, f"{library.value}_raw_dir"))
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".pdf", ".md", ".markdown"}:
            continue
        text = (
            _read_pdf(path, config)
            if path.suffix.lower() == ".pdf"
            else path.read_text(encoding="utf-8")
        )
        yield from _records(text, path.relative_to(root).as_posix(), library, config, llm)


def build_dual_library_indexes(
    config: RAGConfig, *, llm: LLMConfig | None = None
) -> dict[str, Path]:
    llm = llm or providers.settings()
    paths = {lib.value: index_path(config, lib) for lib in LibraryType}
    if len({path.resolve() for path in paths.values()}) != len(paths):
        raise ValueError("Each library needs its own index directory")
    with ExitStack() as stack:
        staged = {}
        total = 0
        for library in LibraryType:
            path = paths[library.value]
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temp = Path(tmp.name)
            stack.callback(temp.unlink, missing_ok=True)
            total += write_index(temp, _library_records(config, library, llm), llm)
            staged[path] = temp
        if not total:
            raise ValueError("No book passages found. Add a PDF or Markdown source first.")
        for path, temp in staged.items():
            os.replace(temp, path)
    return paths
