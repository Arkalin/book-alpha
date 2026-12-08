"""Parse research sources, distill mechanism cards and publish dual-library indexes."""

from __future__ import annotations

import hashlib
import logging
import os
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from bookalpha.config import LLMConfig, RAGConfig
from bookalpha.schemas import ChunkMetadata, KnowledgeCard, LibraryType
from bookalpha.schemas.rag import EpubLocation

from . import providers
from .index import IndexLayout, write_index
from .parsing import parse_book_pdf as parse_book_pdf
from .parsing import passages, prose_passages


def _card(
    text: str,
    *,
    book: str,
    chapter: str,
    page: int | None,
    epub_location: EpubLocation | None,
    library_type: LibraryType,
    chunk_id: str,
    citation: str | None,
    llm: LLMConfig,
) -> KnowledgeCard:
    source = {
        "book": book,
        "chapter": chapter,
        "page": page,
        "library_type": library_type,
        **({"epub_location": epub_location.model_dump(mode="json")} if epub_location else {}),
    }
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
        epub_location=chunk.epub_location,
        library_type=chunk.library_type,
        chunk_id=chunk.chunk_id,
        citation=chunk.citation,
        llm=providers.settings(),
    )


def _records(
    sections: Iterable[tuple[str, str, int | None, EpubLocation | None, str]],
    library_type: LibraryType,
    llm: LLMConfig,
) -> Iterator[tuple[ChunkMetadata, KnowledgeCard]]:
    occurrences: Counter[str] = Counter()
    for book, chapter, page, location, text in sections:
        # A stored citation must never silently resolve to replacement text after a rebuild.
        identity = [library_type.value, book, chapter, str(page), text]
        if location is not None:
            identity.extend(("epub", location.model_dump_json()))
        digest = hashlib.sha256("\0".join(identity).encode()).hexdigest()[:24]
        occurrences[digest] += 1
        position = location.label() if location is not None else f"p. {page}"
        card = _card(
            text,
            book=book,
            chapter=chapter,
            page=page,
            epub_location=location,
            library_type=library_type,
            chunk_id=f"{digest}-{occurrences[digest]}",
            llm=llm,
            citation=f"{book}, {chapter}, {position}",
        )
        raw = card.model_dump(exclude={"applicable_regimes", "failure_modes", "text", "is_card"})
        yield ChunkMetadata(**raw, text=text), card


def chunk_markdown(
    markdown: str, *, book: str, library_type: LibraryType, config: RAGConfig
) -> list[ChunkMetadata]:
    return [
        chunk
        for chunk, _ in _records(
            _markdown_chunks(markdown, book, config), library_type, providers.settings()
        )
    ]


def _markdown_chunks(
    markdown: str, book: str, config: RAGConfig
) -> Iterator[tuple[str, str, int, None, str]]:
    for chapter, page, text in passages(markdown, config.chunking):
        yield book, chapter, page, None, text


def _epub_chunks(
    path: Path, relative_path: str, config: RAGConfig
) -> Iterator[tuple[str, str, None, EpubLocation, str]]:
    try:
        from .epub import read_epub
    except ImportError as exc:
        raise ImportError("EPUB ingestion requires lxml; install bookalpha[rag].") from exc

    for section in read_epub(path):
        starts = []
        offset = 0
        for paragraph in section.paragraphs:
            starts.append(offset)
            offset += len(paragraph) + 2  # The canonical separator is a blank line.
        for start, text in prose_passages("\n\n".join(section.paragraphs), config.chunking):
            index = bisect_right(starts, start) - 1
            yield (
                section.book,
                section.chapter,
                None,
                EpubLocation(
                    source_path=relative_path,
                    member=section.member,
                    section=section.section,
                    block=section.first_block + index,
                    character=start - starts[index] + 1,
                ),
                text,
            )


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
        suffix = path.suffix.lower()
        if suffix not in {".epub", ".pdf", ".md", ".markdown"} or not path.is_file():
            continue
        relative_path = path.relative_to(root).as_posix()
        if suffix == ".epub":
            yield from _records(_epub_chunks(path, relative_path, config), library, llm)
        else:
            text = _read_pdf(path, config) if suffix == ".pdf" else path.read_text(encoding="utf-8")
            yield from _records(_markdown_chunks(text, relative_path, config), library, llm)


def build_dual_library_indexes(
    config: RAGConfig, *, llm: LLMConfig | None = None
) -> dict[str, Path]:
    llm = llm or providers.settings()
    layout = IndexLayout(config)
    version = uuid4().hex
    paths = layout.archives(version)
    with ExitStack() as unpublished:
        total = 0
        for library, path in paths.items():
            path.parent.mkdir(parents=True)
            unpublished.callback(path.parent.rmdir)
            unpublished.callback(path.unlink, missing_ok=True)
            total += write_index(path, _library_records(config, library, llm), llm)
            with ZipFile(path) as archive:
                corrupt = archive.testzip()
                if corrupt is not None:
                    raise BadZipFile(f"Invalid index member {corrupt} in {path}")
        if not total:
            raise ValueError("No book passages found. Add an EPUB, PDF, or Markdown source first.")

        with NamedTemporaryFile(dir=layout.pointer.parent, delete=False) as pointer:
            pending = Path(pointer.name)
            unpublished.callback(pending.unlink, missing_ok=True)
            pointer.write(version.encode("ascii"))
        os.replace(pending, layout.pointer)
        # Older versions can still be in use by readers that opened the previous pointer.
        unpublished.pop_all()
    return {lib.value: path for lib, path in paths.items()}
