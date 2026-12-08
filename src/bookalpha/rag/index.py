"""One self-contained, replaceable index file per library."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from bookalpha.config import LLMConfig, ModelEndpointConfig, RAGConfig
from bookalpha.schemas import ChunkMetadata, KnowledgeCard, LibraryType

from . import providers

RUN_INDEX_VERSION_FILE = "rag_index_version.json"
RUN_INDEX_RELEASE_FILE = "rag_index_release.sha256"


def _validate_version(version: object, source: Path) -> str:
    if not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{32}", version):
        raise ValueError(f"Invalid index version in {source}")
    return version


def load_run_index_version(run_dir: Path) -> str | None:
    """Read an experiment's immutable index version, or None for older artifacts."""
    path = run_dir / RUN_INDEX_VERSION_FILE
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise ValueError(f"Invalid index version metadata in {path}") from exc
    if not isinstance(document, dict) or document.keys() != {"version"}:
        raise ValueError(f"Invalid index version metadata in {path}")
    return _validate_version(document["version"], path)


def save_run_index_version(run_dir: Path, version: str) -> None:
    path = run_dir / RUN_INDEX_VERSION_FILE
    payload = json.dumps({"version": _validate_version(version, path)}) + "\n"
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, delete=False) as stream:
            pending = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


class IndexLayout:
    """A pair of configured directories shares one atomic publication pointer."""

    def __init__(self, config: RAGConfig) -> None:
        self.directories = {
            lib: Path(getattr(config.libraries, f"{lib.value}_index_dir")).resolve()
            for lib in LibraryType
        }
        ideas = self.directories[LibraryType.ALPHA_IDEA]
        remedies = self.directories[LibraryType.REMEDIATION]
        if ideas == remedies:
            raise ValueError("Each library needs its own index directory")
        # Pairs may share one of their directories. Moving the pair together preserves its key.
        location = (
            os.path.relpath(remedies, ideas) if ideas.drive == remedies.drive else str(remedies)
        )
        pair = hashlib.sha256(os.fsencode(location)).hexdigest()[:24]
        self.pointer = ideas / f"current-{pair}"

    def archives(self, version: str) -> dict[LibraryType, Path]:
        _validate_version(version, self.pointer)
        return {
            lib: directory / "versions" / version / "hybrid.zip"
            for lib, directory in self.directories.items()
        }

    @contextmanager
    def publish_lock(self) -> Iterator[None]:
        self.pointer.parent.mkdir(parents=True, exist_ok=True)
        lock = self.pointer.with_suffix(".build-lock")
        lock.mkdir(mode=0o700)
        try:
            yield
        finally:
            lock.rmdir()

    def published_version(self) -> str | None:
        try:
            version = self.pointer.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            return None
        return _validate_version(version, self.pointer)

    def published(self) -> dict[LibraryType, Path]:
        version = self.published_version()
        if version is None:
            # Indexes built before versioned publication remain readable during migration.
            return {lib: directory / "hybrid.zip" for lib, directory in self.directories.items()}
        return self.archives(version)

    def release_digest(self, version: str) -> str | None:
        """Verify a planned release and return the digest to persist alongside the run pin."""
        paths = self.archives(version)
        path = paths[LibraryType.ALPHA_IDEA].with_name("manifest.json")
        if not path.exists():
            return None
        data = path.read_bytes()
        manifest = json.loads(data)
        if manifest.get("version") != version or manifest.get("release") not in (
            "strict",
            "research_audited",
        ):
            raise ValueError(
                "Index manifest is not for a pinned strict or research-audited release"
            )
        for library, archive in paths.items():
            with archive.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != manifest["archives"][library.value]["sha256"]:
                raise ValueError(f"Pinned {library.value} archive SHA-256 mismatch")
        return hashlib.sha256(data).hexdigest()


def tokenize(text: str) -> list[str]:
    import jieba  # type: ignore[import-not-found,import-untyped]

    parts = re.findall(r"\\[a-zA-Z]+|[\u3400-\u9fff]+|[a-z0-9_]+|[+*/^=<>-]", text.lower())
    return [
        word
        for part in parts
        for word in (jieba.lcut(part) if "\u3400" <= part[0] <= "\u9fff" else [part])
    ]


def card_document(card: KnowledgeCard) -> str:
    return "\n".join(
        [
            card.book,
            card.chapter,
            card.mechanism_summary,
            *card.proxy_hints,
            *card.applicable_regimes,
            *card.failure_modes,
        ]
    )


def write_index(
    path: Path,
    records: Iterator[tuple[ChunkMetadata, KnowledgeCard]],
    llm: LLMConfig,
    *,
    source_positions: list[tuple[str, int]] | None = None,
) -> int:
    import faiss  # type: ignore[import-not-found,import-untyped]

    index = None
    documents: list[str] = []
    count = 0

    def add_batch() -> None:
        nonlocal index
        vectors = providers.embed(documents, llm.embedding)
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        documents.clear()

    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        with archive.open("records.jsonl", "w") as stream:
            for chunk, card in records:
                document = card_document(card)
                row = [
                    chunk.model_dump(mode="json"),
                    card.model_dump(mode="json"),
                    tokenize(f"{document}\n{chunk.text}"),
                ]
                stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                documents.append(document)
                count += 1
                if len(documents) == 32:
                    add_batch()
        if documents:
            add_batch()
        if index is not None:
            archive.writestr("dense.faiss", faiss.serialize_index(index).tobytes())
        archive.writestr("embedding-model", llm.embedding.model)
        if source_positions is not None:
            if len(source_positions) != count:
                raise ValueError("Source position count does not match index records")
            archive.writestr("source-positions.json", json.dumps(source_positions))
    return count


class LibraryIndex:
    def __init__(self, path: Path) -> None:
        import faiss  # type: ignore[import-not-found,import-untyped]
        from rank_bm25 import BM25Okapi  # type: ignore[import-not-found,import-untyped]

        self.chunks: list[ChunkMetadata] = []
        self.cards: list[KnowledgeCard] = []
        self.positions: dict[str, int] = {}
        self.source_positions: list[tuple[str, int]] = []
        corpus = []
        with ZipFile(path) as archive:
            self.model = archive.read("embedding-model").decode()
            if "source-positions.json" in archive.namelist():
                self.source_positions = [
                    (str(source), int(ordinal))
                    for source, ordinal in json.loads(archive.read("source-positions.json"))
                ]
            with archive.open("records.jsonl") as records:
                for line in records:
                    raw, card, tokens = json.loads(line)
                    chunk = ChunkMetadata.model_validate(raw)
                    self.positions[chunk.chunk_id] = len(self.chunks)
                    self.chunks.append(chunk)
                    self.cards.append(KnowledgeCard.model_validate(card))
                    corpus.append(tokens)
            self.dense = (
                faiss.deserialize_index(np.frombuffer(archive.read("dense.faiss"), dtype="uint8"))
                if corpus
                else None
            )
        self.sparse = BM25Okapi(corpus) if corpus else None
        if self.source_positions and len(self.source_positions) != len(self.chunks):
            raise ValueError("Invalid index source positions")

    def candidates(
        self, query: str, eligible: set[int], k: int, rrf: int, embedding: ModelEndpointConfig
    ) -> list[int]:
        if self.model != embedding.model:
            raise ValueError("Embedding model changed. Rebuild the library indexes.")
        vectors = providers.embed([query], embedding)
        if self.dense is None or self.sparse is None:
            return []
        if vectors.shape[1] != self.dense.d:
            raise ValueError("Embedding dimension changed. Rebuild the library indexes.")
        _, neighbors = self.dense.search(vectors, len(self.chunks))
        sparse = self.sparse.get_scores(tokenize(query))
        # BM25 can have legitimate negative IDF on tiny corpora. Ignore zero-hit rows.
        dense_order = [int(i) for i in neighbors[0] if i in eligible]
        sparse_order = sorted(
            (i for i in eligible if sparse[i] != 0), key=lambda i: (-sparse[i], i)
        )
        scores: dict[int, float] = {}
        for order in (dense_order, sparse_order):
            for rank, i in enumerate(order[:k], start=1):
                scores[i] = scores.get(i, 0) + 1 / (rrf + rank)
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]
