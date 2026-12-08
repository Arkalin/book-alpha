"""Persistence and prompt context tests for evolution memory."""

import os
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel, ValidationError

from bookalpha.agents import memory
from bookalpha.schemas import (
    ChapterCoverage,
    ChapterCoverageEntry,
    CreativeExtension,
    DecaySymptom,
    DerivationType,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    FactorFamily,
    LibraryType,
    NodeStatus,
    RunManifest,
    SourceClaim,
)

DEMO_RUN = Path(__file__).resolve().parents[1] / "fixtures" / "runs" / "demo"
CHECKPOINT_TIME = datetime(2024, 1, 1, tzinfo=UTC)
_RecordT = TypeVar("_RecordT", bound=BaseModel)


@pytest.mark.parametrize("unterminated", [False, True], ids=["terminated", "unterminated"])
@pytest.mark.parametrize(
    ("filename", "append", "load", "model", "id_field"),
    [
        (
            "evolution_tree.jsonl",
            memory.append_evolution_node,
            memory.load_evolution_tree,
            EvolutionNode,
            "node_id",
        ),
        (
            "experience_memory.jsonl",
            memory.append_experience_entry,
            memory.load_experience_memory,
            ExperienceEntry,
            "entry_id",
        ),
        ("events.jsonl", memory.append_event, memory.load_events, EventRecord, "event_id"),
    ],
)
def test_jsonl_append_and_load_in_write_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    append: Callable[[str | Path, _RecordT], None],
    load: Callable[[str | Path], list[_RecordT]],
    model: type[_RecordT],
    id_field: str,
    unterminated: bool,
) -> None:
    run_dir = tmp_path / "new" / "run"
    path = run_dir / filename
    assert load(run_dir) == []
    assert not run_dir.exists()

    fixture_records = [
        model.model_validate_json(line) for line in (DEMO_RUN / filename).read_bytes().splitlines()
    ]
    assert load(DEMO_RUN) == fixture_records
    first = fixture_records[-1]
    second = first.model_copy(update={id_field: "先前记录"})

    synced_contents = []
    real_fsync = os.fsync

    def observe_fsync(descriptor: int) -> None:
        synced_contents.append(path.read_bytes())
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", observe_fsync)
    append(str(run_dir), first)
    first_line = (first.model_dump_json() + "\n").encode("utf-8")
    assert path.read_bytes() == first_line
    if unterminated:
        path.write_bytes(first_line.removesuffix(b"\n"))
    append(run_dir, second)
    both_lines = first_line + (second.model_dump_json() + "\n").encode("utf-8")
    assert path.read_bytes() == both_lines
    assert synced_contents == [first_line, both_lines]
    assert load(str(run_dir)) == [first, second]

    with pytest.raises(ValidationError, match=id_field):
        append(run_dir, first.model_copy(update={id_field: None}))
    assert path.read_bytes() == both_lines
    assert synced_contents == [first_line, both_lines]

    path.write_bytes(b"\n \t\r\n" + both_lines + b"\t ")
    assert load(run_dir) == [first, second]
    path.write_bytes(both_lines + b"\n{invalid}\n")
    with pytest.raises(ValidationError, match="Invalid JSON"):
        load(run_dir)
    path.write_bytes(both_lines + b"{}\n")
    with pytest.raises(ValidationError):
        load(run_dir)
    path.write_bytes(b"")
    assert load(run_dir) == []


@pytest.mark.parametrize(
    ("filename", "save", "load", "initial", "replacement"),
    [
        (
            "chapter_coverage.json",
            memory.update_chapter_coverage,
            memory.load_chapter_coverage,
            ChapterCoverage(exp_id="run"),
            ChapterCoverage(exp_id="run", updated_at=CHECKPOINT_TIME),
        ),
        (
            "manifest.json",
            memory.save_manifest,
            memory.load_manifest,
            RunManifest(
                status="running",
                budget=3,
                evaluated=0,
                exp_id="run",
                ablation_name="full",
                is_mock=False,
            ),
            RunManifest(
                status="paused",
                budget=3,
                evaluated=1,
                exp_id="run",
                ablation_name="full",
                is_mock=False,
                resume_from_node_id="node-1",
            ),
        ),
    ],
)
def test_atomic_json_overwrite_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    save: Callable[[str | Path, _RecordT], Path],
    load: Callable[[str | Path], _RecordT | None],
    initial: _RecordT,
    replacement: _RecordT,
) -> None:
    run_dir = tmp_path / "run"
    target = run_dir / filename
    initial_json = initial.model_dump_json(indent=2) + "\n"
    replacement_json = replacement.model_dump_json(indent=2) + "\n"
    assert save(str(run_dir), initial) == target
    assert target.read_text(encoding="utf-8") == initial_json
    assert load(run_dir) == initial
    assert list(run_dir.iterdir()) == [target]

    real_fsync = os.fsync
    steps = []

    def observe_fsync(descriptor: int) -> None:
        [temporary] = [path for path in run_dir.iterdir() if path != target]
        assert temporary.read_text(encoding="utf-8") == replacement_json
        real_fsync(descriptor)
        steps.append("fsync")

    def fail_replace(source: Path, destination: Path) -> None:
        assert source != destination == target
        assert source.parent == run_dir
        assert source.read_text(encoding="utf-8") == replacement_json
        assert destination.read_text(encoding="utf-8") == initial_json
        steps.append("replace")
        raise OSError("simulated replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", observe_fsync)
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            save(run_dir, replacement)

    assert steps == ["fsync", "replace"]
    assert load(run_dir) == initial
    assert list(run_dir.iterdir()) == [target]
    assert save(run_dir, replacement) == target
    assert target.read_text(encoding="utf-8") == replacement_json
    assert load(str(run_dir)) == replacement
    assert list(run_dir.iterdir()) == [target]


def test_load_optional_coverage_and_required_manifest(tmp_path: Path) -> None:
    assert memory.load_chapter_coverage(tmp_path) is None
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        memory.load_manifest(tmp_path)

    coverage = memory.load_chapter_coverage(DEMO_RUN)
    assert coverage is not None
    assert coverage.entries[0].acceptance_rate == 1 / 3
    assert memory.load_manifest(DEMO_RUN).last_event_id == memory.load_events(DEMO_RUN)[-1].event_id


def test_completed_manifest_requires_cleared_cursor(tmp_path: Path) -> None:
    paused = RunManifest(
        status="paused",
        budget=2,
        evaluated=1,
        exp_id="run",
        ablation_name="full",
        is_mock=False,
        resume_from_node_id="node-1",
    )
    path = memory.save_manifest(tmp_path, paused)
    invalid = paused.model_copy(update={"status": "completed", "evaluated": 2})
    with pytest.raises(ValidationError, match="cannot have a resume cursor"):
        memory.save_manifest(tmp_path, invalid)
    assert memory.load_manifest(tmp_path) == paused

    path.write_text(invalid.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValidationError, match="cannot have a resume cursor"):
        memory.load_manifest(tmp_path)

    completed = invalid.model_copy(update={"resume_from_node_id": None, "last_event_id": "event-7"})
    assert memory.save_manifest(tmp_path, completed) == path
    assert '"resume_from_node_id": null' in path.read_text(encoding="utf-8")
    assert memory.load_manifest(tmp_path) == completed


def _experience(
    entry_id: str,
    *,
    factor_family: FactorFamily = FactorFamily.REVERSAL,
    symptoms: Sequence[DecaySymptom] = (),
    delta: float = 0.0,
    created_at: datetime | None = None,
) -> ExperienceEntry:
    return ExperienceEntry(
        entry_id=entry_id,
        node_id="node-1",
        factor_family=factor_family,
        decay_symptoms=list(symptoms),
        revision_type="scaling",
        delta_fitness=delta,
        outcome=NodeStatus.REFINED,
        lesson="Consider scaling.",
        created_at=created_at,
    )


def test_experience_ranking_rewards_factor_family_match() -> None:
    matching = _experience("matching")
    other = _experience("other", factor_family=FactorFamily.MOMENTUM, delta=2.0)
    assert memory.select_relevant_experiences(
        (matching, other), factor_family=FactorFamily.REVERSAL, top_k=1
    ) == [matching]


def test_experience_ranking_uses_overlap_and_jaccard() -> None:
    first, second, extra = (
        DecaySymptom.SIGN_FLIP,
        DecaySymptom.COST_EROSION,
        DecaySymptom.TEMPORAL_DECAY,
    )
    exact = _experience("exact", symptoms=[first, second])
    noisy = _experience("noisy", symptoms=[first, second, extra])
    partial = _experience("partial", symptoms=[first, first])
    unrelated = _experience("unrelated", symptoms=[extra], delta=2.0)
    assert memory.select_relevant_experiences(
        [exact, noisy, partial, unrelated], decay_symptoms=[first, second], top_k=3
    ) == [exact, noisy, partial]


def test_experience_ranking_uses_capped_absolute_fitness_and_write_order() -> None:
    largest = _experience("largest", delta=-9.0)
    newest_capped = _experience("newest-capped", delta=2.0)
    loss = _experience("loss", delta=-1.5)
    gain = _experience("gain", delta=0.5)
    entries = [largest, loss, newest_capped, gain]
    assert memory.select_relevant_experiences(entries) == [newest_capped, largest, loss, gain]
    assert memory.select_relevant_experiences(entries, top_k=0) == []
    assert memory.select_relevant_experiences(entries, top_k=-1) == []
    assert memory.select_relevant_experiences([]) == []


def test_experience_ranking_prefers_creation_time_for_equal_scores() -> None:
    newer = _experience("newer", created_at=CHECKPOINT_TIME)
    same_time = _experience("same-time", created_at=datetime(2024, 1, 1))
    older = _experience(
        "older", created_at=datetime(2024, 1, 1, 1, tzinfo=timezone(timedelta(hours=2)))
    )
    undated = _experience("undated")

    entries = [newer, same_time, older, undated]
    assert memory.select_relevant_experiences(entries) == [same_time, newer, older, undated]


def test_mask_symptoms_ignores_them_in_ranking_and_returns_independent_copies() -> None:
    older = _experience("older", symptoms=[DecaySymptom.SIGN_FLIP])
    newer = _experience("newer", symptoms=[DecaySymptom.COST_EROSION])
    entries = [older, newer]
    requested = [DecaySymptom.SIGN_FLIP]
    assert memory.select_relevant_experiences(entries, decay_symptoms=requested, top_k=1) == [older]

    selected = memory.select_relevant_experiences(
        entries, decay_symptoms=requested, mask_symptoms=True
    )
    assert [entry.entry_id for entry in selected] == ["newer", "older"]
    for entry, original in zip(selected, reversed(entries), strict=True):
        assert entry is not original
        assert entry == original.model_copy(update={"decay_symptoms": []})
        assert DecaySymptom.SIGN_FLIP.value not in entry.model_dump_json()
        entry.decay_symptoms.append(DecaySymptom.TEMPORAL_DECAY)
    assert older.decay_symptoms == [DecaySymptom.SIGN_FLIP]
    assert newer.decay_symptoms == [DecaySymptom.COST_EROSION]


@pytest.mark.parametrize("symptom", list(DecaySymptom))
def test_mask_symptoms_redacts_only_standalone_lesson_labels(symptom: DecaySymptom) -> None:
    label = symptom.value
    embedded = f"X_{label} and {label}_SUFFIX"
    lesson = f"Saw {label.lower()} ({label}), keep {embedded}."
    original = _experience("entry").model_copy(update={"lesson": lesson})

    [selected] = memory.select_relevant_experiences([original], mask_symptoms=True)

    assert selected.lesson == f"Saw [masked_symptom] ([masked_symptom]), keep {embedded}."
    assert original.lesson == lesson


def _coverage_rows(
    coverage: ChapterCoverage,
) -> list[tuple[LibraryType, str, str, int, int, float]]:
    return [
        (
            entry.library_type,
            entry.book,
            entry.chapter,
            entry.explored_count,
            entry.accepted_count,
            entry.acceptance_rate,
        )
        for entry in coverage.entries
    ]


def test_record_chapter_coverage_counts_and_sorts_each_key() -> None:
    coverage = ChapterCoverage(exp_id="run")
    idea, remedy = LibraryType.ALPHA_IDEA, LibraryType.REMEDIATION
    for library, book, chapter, accepted in [
        (remedy, "Notes", "B", True),
        (idea, "Notes", "B", False),
        (idea, "Notes", "A", False),
        (idea, "Notes", "B", False),
        (idea, "Notes", "B", True),
        (idea, "Guide", "A", True),
        (remedy, "Notes", "B", False),
    ]:
        coverage = memory.record_chapter_coverage(
            coverage,
            library_type=library,
            book=book,
            chapter=chapter,
            accepted=accepted,
            updated_at=CHECKPOINT_TIME,
        )
    assert coverage.updated_at == CHECKPOINT_TIME
    assert _coverage_rows(coverage) == [
        (idea, "Guide", "A", 1, 1, 1.0),
        (idea, "Notes", "A", 1, 0, 0.0),
        (idea, "Notes", "B", 3, 1, 1 / 3),
        (remedy, "Notes", "B", 2, 1, 0.5),
    ]


def _node(
    node_id: str,
    iteration: int,
    status: NodeStatus,
    claims: Sequence[tuple[str, str | None]],
) -> EvolutionNode:
    return EvolutionNode(
        node_id=node_id,
        seed_id="seed",
        iteration=iteration,
        derivation_type=DerivationType.STRUCTURAL_TWIST,
        status=status,
        source_claim=[
            SourceClaim(chunk_id=chunk_id, book="Notes", chapter=chapter, page=1, summary="Claim")
            for chunk_id, chapter in claims
        ],
        creative_extension=CreativeExtension(
            delta_from_source="Rescale the signal",
            economic_mechanism="Mean reversion",
            formula_latex="x / 2",
        ),
    )


def test_aggregate_chapter_coverage_deduplicates_claims_and_resolves_libraries() -> None:
    idea, remedy = LibraryType.ALPHA_IDEA, LibraryType.REMEDIATION
    nodes = [
        _node(
            "initial",
            0,
            NodeStatus.ACCEPTED,
            [
                ("idea-1", " Shared "),
                ("idea-2", "Shared"),
                ("idea-3", None),
                ("idea-4", "  "),
                ("remedy-initial", "Initial"),
            ],
        ),
        _node(
            "rejected",
            1,
            NodeStatus.REJECTED,
            [
                ("idea-1", "Shared"),
                ("remedy-1", "Shared"),
                ("mapped-1", "Shared"),
            ],
        ),
        _node(
            "accepted",
            1,
            NodeStatus.ACCEPTED,
            [
                ("remedy-1", "Shared"),
                ("remedy-2", "Shared"),
                ("remedy-override", "Mapped"),
            ],
        ),
        _node("no-claims", 0, NodeStatus.ACCEPTED, []),
    ]
    coverage = memory.aggregate_chapter_coverage(
        "run",
        nodes,
        chunk_library_map={"mapped-1": remedy, "remedy-override": idea},
        updated_at=CHECKPOINT_TIME,
    )
    assert coverage.exp_id == "run"
    assert coverage.updated_at == CHECKPOINT_TIME
    assert _coverage_rows(coverage) == [
        (idea, "Notes", "General", 1, 1, 1.0),
        (idea, "Notes", "Mapped", 1, 1, 1.0),
        (idea, "Notes", "Shared", 2, 1, 0.5),
        (remedy, "Notes", "Initial", 1, 1, 1.0),
        (remedy, "Notes", "Shared", 2, 1, 0.5),
    ]

    started = datetime.now(UTC)
    fallback = memory.aggregate_chapter_coverage("run", [nodes[2]])
    assert _coverage_rows(fallback) == [
        (remedy, "Notes", "Mapped", 1, 1, 1.0),
        (remedy, "Notes", "Shared", 1, 1, 1.0),
    ]
    assert fallback.updated_at is not None
    assert started <= fallback.updated_at <= datetime.now(UTC)


def test_persisted_library_map_rebuilds_coverage_without_id_heuristics(tmp_path) -> None:
    remedy = LibraryType.REMEDIATION
    id_ = "cfe13eff53f6f3727f955337-1"
    node = _node("restored", 1, NodeStatus.ACCEPTED, [(id_, "Methods"), ("remedy-unknown", "Gap")])
    assert memory.load_chunk_libraries(tmp_path) == {}
    memory.save_chunk_libraries(tmp_path, {id_: remedy})
    coverage = memory.aggregate_chapter_coverage(
        "run",
        [node],
        chunk_library_map=memory.load_chunk_libraries(tmp_path),
        authoritative_libraries=True,
    )
    assert _coverage_rows(coverage) == [(remedy, "Notes", "Methods", 1, 1, 1.0)]


def test_coverage_hint_reports_counts_and_caps_chapters() -> None:
    coverage = ChapterCoverage(exp_id="run")
    assert memory.format_chapter_coverage_hint(coverage) == "暂无章节探索记录"
    coverage.entries = [
        ChapterCoverageEntry(
            library_type=LibraryType.ALPHA_IDEA,
            book="Notes",
            chapter="Reversals",
            explored_count=1,
        ),
        ChapterCoverageEntry(
            library_type=LibraryType.REMEDIATION,
            book="Notes",
            chapter="Costs",
            explored_count=3,
            accepted_count=1,
            acceptance_rate=1 / 3,
        ),
    ]
    hint = memory.format_chapter_coverage_hint(coverage, max_entries=1)
    assert "remediation / Notes / Costs" in hint
    assert "探索 3 次，接受 1 次，接受率 33.3%" in hint
    assert "Reversals" not in hint
