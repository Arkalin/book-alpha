"""Interfaces for building and running the evolution graph."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from bookalpha.config import ExperimentConfig


def build_evolution_graph(config: ExperimentConfig) -> Any:
    raise NotImplementedError(
        "bookalpha.agents.graph.build_evolution_graph is not implemented yet (planned for M4)."
    )


def run_evolution_loop(config: ExperimentConfig, *, exp_id: str, resume: bool = False) -> Path:
    raise NotImplementedError(
        "bookalpha.agents.graph.run_evolution_loop is not implemented yet (planned for M4)."
    )
