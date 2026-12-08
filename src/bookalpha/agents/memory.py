"""Persist evolution artifacts and summarize prior runs for agent prompts."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from math import isnan
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypeVar

from pydantic import BaseModel, TypeAdapter

from bookalpha.schemas import (
    ChapterCoverage,
    ChapterCoverageEntry,
    DecaySymptom,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    FactorFamily,
    LibraryType,
    NodeStatus,
    RunManifest,
)

_ModelT = TypeVar("_ModelT", bound=BaseModel)
_ChapterKey = tuple[LibraryType, str, str]
_LIBRARIES = TypeAdapter(dict[str, LibraryType])
_LIBRARY_FILE = "chunk_library_map.json"
_SYMPTOM_LABELS = re.compile(
    r"\b(?:" + "|".join(re.escape(symptom.value) for symptom in DecaySymptom) + r")\b",
    re.IGNORECASE,
)


def _validated_json(record: BaseModel, *, indent: int | None = None) -> str:
    # Validate what will be read back, including models modified after construction.
    payload = record.model_dump_json(indent=indent, warnings=False)
    type(record).model_validate_json(payload)
    return payload


def load_chunk_libraries(run_dir: Path) -> dict[str, LibraryType]:
    try:
        return _LIBRARIES.validate_json((run_dir / _LIBRARY_FILE).read_bytes())
    except FileNotFoundError:
        return {}


def save_chunk_libraries(run_dir: Path, libraries: dict[str, LibraryType]) -> None:
    destination = run_dir / _LIBRARY_FILE
    temporary = None
    try:
        with NamedTemporaryFile(dir=run_dir, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_LIBRARIES.dump_json(libraries))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _append_jsonl(path: Path, record: BaseModel) -> None:
    line = (_validated_json(record) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.seek(0, os.SEEK_END) > 0:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                line = b"\n" + line
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def _load_jsonl(path: Path, model: type[_ModelT]) -> list[_ModelT]:
    try:
        with path.open("rb") as stream:
            return [model.model_validate_json(line) for line in stream if line.strip()]
    except FileNotFoundError:
        return []


def _write_json_atomically(path: Path, record: BaseModel) -> Path:
    payload = _validated_json(record, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def append_evolution_node(run_dir: str | Path, node: EvolutionNode) -> None:
    _append_jsonl(Path(run_dir) / "evolution_tree.jsonl", node)


def load_evolution_tree(run_dir: str | Path) -> list[EvolutionNode]:
    return _load_jsonl(Path(run_dir) / "evolution_tree.jsonl", EvolutionNode)


def append_experience_entry(run_dir: str | Path, entry: ExperienceEntry) -> None:
    _append_jsonl(Path(run_dir) / "experience_memory.jsonl", entry)


def load_experience_memory(run_dir: str | Path) -> list[ExperienceEntry]:
    return _load_jsonl(Path(run_dir) / "experience_memory.jsonl", ExperienceEntry)


def update_chapter_coverage(run_dir: str | Path, coverage: ChapterCoverage) -> Path:
    return _write_json_atomically(Path(run_dir) / "chapter_coverage.json", coverage)


def append_event(run_dir: str | Path, event: EventRecord) -> None:
    _append_jsonl(Path(run_dir) / "events.jsonl", event)


def load_events(run_dir: str | Path) -> list[EventRecord]:
    return _load_jsonl(Path(run_dir) / "events.jsonl", EventRecord)


def load_chapter_coverage(run_dir: str | Path) -> ChapterCoverage | None:
    try:
        payload = (Path(run_dir) / "chapter_coverage.json").read_bytes()
    except FileNotFoundError:
        return None
    return ChapterCoverage.model_validate_json(payload)


def save_manifest(run_dir: str | Path, manifest: RunManifest) -> Path:
    return _write_json_atomically(Path(run_dir) / "manifest.json", manifest)


def load_manifest(run_dir: str | Path) -> RunManifest:
    return RunManifest.model_validate_json((Path(run_dir) / "manifest.json").read_bytes())


def select_relevant_experiences(
    entries: Sequence[ExperienceEntry],
    *,
    factor_family: FactorFamily | None = None,
    decay_symptoms: Sequence[DecaySymptom] = (),
    top_k: int = 5,
    mask_symptoms: bool = False,
) -> list[ExperienceEntry]:
    """Rank by relevance, then creation time when available, then write order."""
    if top_k <= 0 or not entries:
        return []

    requested_symptoms = set() if mask_symptoms else set(decay_symptoms)

    def rank(indexed_entry: tuple[int, ExperienceEntry]) -> tuple[float, float, int]:
        index, entry = indexed_entry
        score = 4.0 if factor_family is not None and entry.factor_family == factor_family else 0.0
        if requested_symptoms:
            entry_symptoms = set(entry.decay_symptoms)
            overlap = len(requested_symptoms & entry_symptoms)
            jaccard = overlap / len(requested_symptoms | entry_symptoms)
            score += 3.0 * overlap + 2.0 * jaccard
        if not isnan(entry.delta_fitness):
            score += min(abs(entry.delta_fitness), 2.0)

        created_at = entry.created_at
        if created_at is None:
            return score, float("-inf"), index
        if created_at.utcoffset() is None:
            created_at = created_at.replace(tzinfo=UTC)
        return score, created_at.timestamp(), index

    selected = [entry for _, entry in sorted(enumerate(entries), key=rank, reverse=True)[:top_k]]
    if mask_symptoms:
        return [
            entry.model_copy(
                update={
                    "decay_symptoms": [],
                    "lesson": _SYMPTOM_LABELS.sub("[masked_symptom]", entry.lesson),
                }
            )
            for entry in selected
        ]
    return selected


def _record_coverage_entry(
    entries: dict[_ChapterKey, ChapterCoverageEntry],
    key: _ChapterKey,
    *,
    accepted: bool,
) -> None:
    previous = entries.get(key)
    explored_count = 1 + (previous.explored_count if previous else 0)
    accepted_count = int(accepted) + (previous.accepted_count if previous else 0)
    library_type, book, chapter = key
    entries[key] = ChapterCoverageEntry(
        library_type=library_type,
        book=book,
        chapter=chapter,
        explored_count=explored_count,
        accepted_count=accepted_count,
        acceptance_rate=accepted_count / explored_count,
    )


def _update_coverage(
    coverage: ChapterCoverage,
    entries: dict[_ChapterKey, ChapterCoverageEntry],
    updated_at: datetime | None,
) -> ChapterCoverage:
    coverage.entries = sorted(
        entries.values(), key=lambda entry: (entry.library_type.value, entry.book, entry.chapter)
    )
    coverage.updated_at = datetime.now(UTC) if updated_at is None else updated_at
    return coverage


def record_chapter_coverage(
    coverage: ChapterCoverage,
    *,
    library_type: LibraryType,
    book: str,
    chapter: str,
    accepted: bool,
    updated_at: datetime | None = None,
) -> ChapterCoverage:
    """Record one chapter outcome and return the updated coverage."""
    entries = {(entry.library_type, entry.book, entry.chapter): entry for entry in coverage.entries}
    _record_coverage_entry(entries, (library_type, book, chapter), accepted=accepted)
    return _update_coverage(coverage, entries, updated_at)


def aggregate_chapter_coverage(
    exp_id: str,
    nodes: Sequence[EvolutionNode],
    *,
    chunk_library_map: Mapping[str, LibraryType] | None = None,
    authoritative_libraries: bool = False,
    updated_at: datetime | None = None,
) -> ChapterCoverage:
    """Count each distinct chapter once per node, including unlabelled chapters."""
    entries: dict[_ChapterKey, ChapterCoverageEntry] = {}
    libraries = {} if chunk_library_map is None else chunk_library_map
    for node in nodes:
        chapters: set[_ChapterKey] = set()
        for claim in node.source_claim:
            library_type = libraries.get(claim.chunk_id)
            if library_type is None:
                if authoritative_libraries:
                    # A claim not found in the pinned release has no verified library.
                    continue
                # Compatibility for old, unpinned synthetic and exported runs.
                library_type = (
                    LibraryType.REMEDIATION
                    if claim.chunk_id.startswith("remedy")
                    else LibraryType.ALPHA_IDEA
                )
            chapter = (claim.chapter or "").strip() or "General"
            chapters.add((library_type, claim.book, chapter))
        for key in chapters:
            _record_coverage_entry(entries, key, accepted=node.status == NodeStatus.ACCEPTED)

    return _update_coverage(ChapterCoverage(exp_id=exp_id), entries, updated_at)


def format_chapter_coverage_hint(coverage: ChapterCoverage, *, max_entries: int = 10) -> str:
    """Summarize the most explored chapters as a soft prompt hint."""
    if not coverage.entries:
        return "暂无章节探索记录"
    if max_entries <= 0:
        return ""
    entries = sorted(
        coverage.entries,
        key=lambda entry: (
            -entry.explored_count,
            entry.library_type.value,
            entry.book,
            entry.chapter,
        ),
    )[:max_entries]
    lines = ["可优先探索覆盖较少的章节。以下是探索次数最多的章节。"]
    for entry in entries:
        lines.append(
            f"- {entry.library_type.value} / {entry.book} / {entry.chapter} "
            f"（探索 {entry.explored_count} 次，接受 {entry.accepted_count} 次，"
            f"接受率 {entry.acceptance_rate:.1%}）"
        )
    return "\n".join(lines)
