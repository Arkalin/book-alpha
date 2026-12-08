"""Import the immutable, independently accepted 19-card remediation bundle."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bookalpha.config import LLMConfig
from bookalpha.schemas import DecaySymptom, LibraryType

from .build_plan import CertifiedArchive
from .index import LibraryIndex
from .pdf import sha256_file

CERTIFIED_COUNT = 19
EMBED_DIMENSION = 384


def verify_index(path: Path, library: LibraryType, model: str) -> LibraryIndex:
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or not {
            "records.jsonl",
            "dense.faiss",
            "embedding-model",
        } <= set(names):
            raise ValueError(f"Invalid index members in {library.value}")
        if archive.testzip() is not None:
            raise BadZipFile(f"CRC failed in {library.value}")
    db = LibraryIndex(path)
    n = len(db.chunks)
    if (
        db.model != model
        or n == 0
        or db.dense is None
        or db.sparse is None
        or db.dense.d != EMBED_DIMENSION
        or not n == len(db.cards) == len(db.positions) == db.dense.ntotal == db.sparse.corpus_size
    ):
        raise ValueError(f"Inconsistent records, dense/sparse counts or model in {library.value}")
    for raw, card in zip(db.chunks, db.cards, strict=True):
        shared = set(type(raw).model_fields) - {"text", "is_card"}
        if (
            raw.library_type != library
            or raw.is_card
            or not card.is_card
            or card.text is not None
            or not raw.text.strip()
            or not raw.citation
            or not raw.book
            or not raw.chapter
            or (raw.page is None) == (raw.epub_location is None)
            or raw.model_dump(include=shared) != card.model_dump(include=shared)
        ):
            raise ValueError(f"Invalid chunk/card pairing or source location in {library.value}")
    return db


def _file_under(root: Path, name: str) -> Path:
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Bundle references a file outside its authorized root")
    return path


def _matches(root: Path, name: str, digest: str) -> None:
    if sha256_file(_file_under(root, name)) != digest:
        raise ValueError("Certified bundle source or model checksum does not match")


def _metadata(
    bundle: Path,
    raw_root: Path,
    plan: CertifiedArchive,
    llm: LLMConfig,
) -> dict[str, tuple[str, str]]:
    try:
        meta = json.loads(_file_under(bundle, "manifest.json").read_text(encoding="utf-8"))
        models = meta["models"]
        if (
            meta["archive_sha256"] != plan.expected_archive_sha256
            or meta["dense_dimension"] != EMBED_DIMENSION
            or any(
                meta[field] != CERTIFIED_COUNT
                for field in ("raw_chunks", "dense_vectors", "bm25_documents")
            )
            or models["embedding"] != llm.embedding.model
            or models["rerank"] != llm.rerank.model
        ):
            raise ValueError("Certified bundle metadata does not match configured archive/models")
        checksums = models["sha256"]
        if set(checksums) != {
            f"models/{role}/{asset}"
            for role in ("embedding", "rerank")
            for asset in ("model.onnx", "tokenizer.json")
        }:
            raise ValueError("Certified bundle must identify exact model and tokenizer artifacts")
        for name, digest in checksums.items():
            _matches(bundle, name, digest)
        for key, filename in (
            ("corpus_yaml_sha256", "corpus.yaml"),
            ("llm_yaml_sha256", "llm-local.yaml"),
            ("rag_yaml_sha256", "rag-local.yaml"),
        ):
            _matches(bundle, filename, meta[key])
        sources = meta["sources"]
        if not sources:
            raise ValueError("Certified bundle has no source provenance")
        for source in sources.values():
            if not source["license"] or not (
                source.get("license_file")
                or source.get("license_locator")
                or source.get("permission")
            ):
                raise ValueError("Certified source is missing license provenance")
            if "file" in source:
                _matches(bundle, "sources/" + source["file"], source["sha256"])
            if "license_file" in source:
                _matches(bundle, "sources/" + source["license_file"], source["license_sha256"])
        entries = meta["entries"]
        if len(entries) != CERTIFIED_COUNT:
            raise ValueError("Certified archive does not have exactly 19 curated entries")
        chunks: dict[str, tuple[str, str]] = {}
        for slug, row in entries.items():
            if row["source"] not in sources or len(row["chunks"]) != 1 or not row["citation"]:
                raise ValueError("Invalid certified entry provenance")
            _matches(raw_root, row["raw_markdown_path"], row["raw_markdown_sha256"])
            chunk_id = row["chunks"][0]["chunk_id"]
            if chunk_id in chunks:
                raise ValueError("Duplicate certified chunk ID")
            chunks[chunk_id] = (slug, row["citation"])
        return chunks
    except (KeyError, AttributeError, TypeError, ValidationError) as exc:
        raise ValueError("Invalid certified bundle metadata") from exc


def import_certified(
    plan: CertifiedArchive, destination: Path, raw_root: Path, llm: LLMConfig
) -> dict[str, str]:
    bundle = Path(plan.bundle_dir).resolve(strict=True)
    source = _file_under(bundle, "hybrid.zip")
    if sha256_file(source) != plan.expected_archive_sha256:
        raise ValueError("Certified archive SHA-256 does not match the build plan")
    chunks = _metadata(bundle, raw_root.resolve(strict=True), plan, llm)
    shutil.copyfile(source, destination)
    if sha256_file(destination) != plan.expected_archive_sha256:
        raise ValueError("Copied certified archive SHA-256 changed")
    with ZipFile(destination) as archive:
        if set(archive.namelist()) != {"records.jsonl", "dense.faiss", "embedding-model"}:
            raise ValueError("Unexpected files in the certified archive")
    db = verify_index(destination, LibraryType.REMEDIATION, llm.embedding.model)
    if db.positions.keys() != chunks.keys() or any(
        card.citation != chunks[card.chunk_id][1] for card in db.cards
    ):
        raise ValueError("Certified archive records do not match curated IDs and citations")
    return {chunk_id: slug for chunk_id, (slug, _) in chunks.items()}


class RemediationQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1)
    symptoms: list[str]
    query: str = Field(min_length=1)
    want: str = Field(min_length=1)
    why: str = ""


def check_remediation_queries(rows: Any) -> list[RemediationQuery]:
    if not isinstance(rows, list):
        raise ValueError("Expected a list of remediation queries")
    queries = [RemediationQuery.model_validate(row) for row in rows]
    if (
        len(queries) != 21
        or len({q.id for q in queries}) != 21
        or {s for q in queries for s in q.symptoms} != {s.value for s in DecaySymptom}
    ):
        raise ValueError("Certified retrieval QA requires the original 21 queries and 15 symptoms")
    return queries
