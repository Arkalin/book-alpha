"""Interfaces for persisting and loading evolution artifacts."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from bookalpha.schemas import ChapterCoverage, EventRecord, EvolutionNode, ExperienceEntry


def append_evolution_node(run_dir: str | Path, node: EvolutionNode) -> None:
    raise NotImplementedError(
        "bookalpha.agents.memory.append_evolution_node is not implemented yet (planned for M4)."
    )


def load_evolution_tree(run_dir: str | Path) -> list[EvolutionNode]:
    raise NotImplementedError(
        "bookalpha.agents.memory.load_evolution_tree is not implemented yet (planned for M4)."
    )


def append_experience_entry(run_dir: str | Path, entry: ExperienceEntry) -> None:
    raise NotImplementedError(
        "bookalpha.agents.memory.append_experience_entry is not implemented yet (planned for M4)."
    )


def load_experience_memory(run_dir: str | Path) -> list[ExperienceEntry]:
    raise NotImplementedError(
        "bookalpha.agents.memory.load_experience_memory is not implemented yet (planned for M4)."
    )


def update_chapter_coverage(run_dir: str | Path, coverage: ChapterCoverage) -> Path:
    raise NotImplementedError(
        "bookalpha.agents.memory.update_chapter_coverage is not implemented yet (planned for M4)."
    )


def append_event(run_dir: str | Path, event: EventRecord) -> None:
    raise NotImplementedError(
        "bookalpha.agents.memory.append_event is not implemented yet (planned for M4)."
    )
