"""Single-seed graph state, runtime handles, and deterministic scheduling."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from random import Random
from typing import TYPE_CHECKING, Any, Final, Literal, TypedDict

from bookalpha.schemas import (
    ChapterCoverage,
    CriticReview,
    DiagnosisReport,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    FactorFamily,
    GatePayload,
    HypothesisSpec,
    LibraryType,
    NodePayload,
    NodeStatus,
    RevisionPlan,
    RunPayload,
    SandboxReport,
    UsageSummary,
)
from bookalpha.utils.usage import record_role_usage

from .memory import append_event

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import pandas as pd

    from bookalpha.config import ExperimentConfig, ExplorationQuotasConfig
    from bookalpha.utils.llm import RoleLLMClient

    from .services import EvolutionServices


ExplorationMode = Literal["single_source", "cross_synthesis", "first_principles"]
EXPLORATION_MODES: Final[tuple[ExplorationMode, ...]] = (
    "single_source",
    "cross_synthesis",
    "first_principles",
)
EventCallback = Callable[[EventRecord], None]


def schedule_exploration_modes(
    count: int, quotas: ExplorationQuotasConfig, *, random_seed: int
) -> list[ExplorationMode]:
    """Assign each seed to the largest cumulative deficit, with seeded tie priority."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if count == 0:
        return []

    weights: dict[ExplorationMode, float] = {
        mode: getattr(quotas, mode) for mode in EXPLORATION_MODES
    }
    priority = [mode for mode in EXPLORATION_MODES if weights[mode] > 0.0]
    total = sum(weights.values())
    normalized = {mode: weights[mode] / total for mode in priority}
    Random(random_seed).shuffle(priority)
    counts = dict.fromkeys(priority, 0)
    schedule: list[ExplorationMode] = []
    for step in range(1, count + 1):
        deficits = {mode: step * normalized[mode] - counts[mode] for mode in priority}
        largest_deficit = max(deficits.values())
        chosen = next(mode for mode in priority if largest_deficit - deficits[mode] <= 1e-12)
        counts[chosen] += 1
        schedule.append(chosen)
    return schedule


def schedule_exploration_mode_for_seed(
    seed_index: int,
    quotas: ExplorationQuotasConfig,
    *,
    random_seed: int,
    use_idea_rag: bool = True,
) -> ExplorationMode:
    if seed_index < 1:
        raise ValueError("seed_index must be at least 1")
    if not use_idea_rag:
        return "first_principles"
    return schedule_exploration_modes(seed_index, quotas, random_seed=random_seed)[-1]


def format_seed_id(seed_index: int) -> str:
    if seed_index < 1:
        raise ValueError("seed_index must be at least 1")
    return f"seed-{seed_index:03d}"


def _parse_positive_suffix(identifier: str, prefix: str) -> int | None:
    match = re.fullmatch(rf"{prefix}0*([1-9][0-9]*)", identifier)
    if match is None:
        return None
    try:
        return int(match[1])
    except ValueError:
        return None


def parse_seed_index(seed_id: str) -> int | None:
    return _parse_positive_suffix(seed_id, "seed-")


def format_node_id(
    *, seed_index: int, iteration: int, critic_attempt: int = 0, coder_attempt: int = 0
) -> str:
    if seed_index < 1:
        raise ValueError("seed_index must be at least 1")
    for name, value in (
        ("iteration", iteration),
        ("critic_attempt", critic_attempt),
        ("coder_attempt", coder_attempt),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    return f"s{seed_index:03d}_i{iteration}_c{critic_attempt}_r{coder_attempt}"


def parse_event_seq(event_id: str) -> int | None:
    return _parse_positive_suffix(event_id, "event-")


@dataclass
class RuntimeContext:
    """Hold per-run services, data, and side effects outside the graph state."""

    exp_id: str
    run_dir: Path
    config: ExperimentConfig
    services: EvolutionServices
    df: pd.DataFrame
    labels: Mapping[int, pd.Series]
    alpha158_factors: Mapping[str, pd.Series]
    evaluator: Any
    diagnostic_frame: pd.DataFrame | None = None
    demo_topic: str | None = None
    pool_factors: dict[str, pd.Series] = field(default_factory=dict)
    nodes: list[EvolutionNode] = field(default_factory=list)
    experiences: list[ExperienceEntry] = field(default_factory=list)
    coverage: ChapterCoverage | None = None
    usage: UsageSummary | None = None
    chunk_library_map: dict[str, LibraryType] = field(default_factory=dict)
    evaluated: int = 0
    event_seq: int = 0
    on_event: EventCallback | None = None
    llm_clients: dict[str, RoleLLMClient] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.coverage is None:
            self.coverage = ChapterCoverage(exp_id=self.exp_id)
        if self.usage is None:
            self.usage = UsageSummary(exp_id=self.exp_id)

    def next_event_id(self) -> str:
        self.event_seq += 1
        return f"event-{self.event_seq}"

    def emit_event(
        self,
        *,
        stage: str,
        payload: RunPayload | NodePayload | GatePayload,
        seed_id: str | None = None,
        node_id: str | None = None,
        role: str | None = None,
        message: str = "",
        persist: bool = True,
    ) -> EventRecord:
        event_type: Literal["run_status", "node_status", "gate_evaluated"]
        if isinstance(payload, RunPayload):
            event_type = "run_status"
        elif isinstance(payload, NodePayload):
            event_type = "node_status"
        elif isinstance(payload, GatePayload):
            event_type = "gate_evaluated"
        else:
            raise TypeError("payload must be a RunPayload, NodePayload, or GatePayload")

        candidate_seq = self.event_seq + 1
        event = EventRecord(
            event_id=f"event-{candidate_seq}",
            exp_id=self.exp_id,
            timestamp=datetime.now(UTC),
            stage=stage,
            event_type=event_type,
            seed_id=seed_id,
            node_id=node_id,
            role=role,
            message=message,
            payload=payload,
        )
        if persist:
            append_event(self.run_dir, event)
        self.event_seq = candidate_seq
        if self.on_event is not None:
            self.on_event(event)
        return event

    def record_usage(
        self, *, role: str, model: str, input_tokens: int, output_tokens: int, retries: int
    ) -> None:
        assert self.usage is not None
        self.usage = record_role_usage(
            self.usage,
            role=role,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            retries=retries,
        )

    def get_llm_client(self, role: str) -> RoleLLMClient:
        if role not in self.llm_clients:
            self.llm_clients[role] = self.services.llm_client_factory(
                self.config.llm, role=role, on_usage=self.record_usage
            )
        return self.llm_clients[role]


class SeedGraphState(TypedDict, total=False):
    """Serializable state for the evolution of a single seed."""

    seed_index: int
    seed_id: str
    exploration_mode: ExplorationMode
    resume_mid_seed: bool
    iteration: int
    critic_attempt: int
    coder_attempt: int
    parent_id: str | None
    base_node_id: str | None
    reverted_from: str | None
    factor_family: FactorFamily | None
    hypothesis: HypothesisSpec | None
    revision_plan: RevisionPlan | None
    seed_evidence_review: CriticReview | None
    critic_review: CriticReview | None
    critic_feedback_history: list[CriticReview]
    code: str | None
    code_diff: str | None
    sandbox_report: SandboxReport | None
    sandbox_feedback_history: list[SandboxReport]
    diagnosis: DiagnosisReport | None
    active_node_id: str | None
    best_node_id: str | None
    best_fitness: float | None
    best_code: str | None
    current_node_id: str | None
    seed_nodes: list[EvolutionNode]
    seed_evaluated_delta: int
    terminal_status: NodeStatus | None
    last_persisted_node_id: str | None
    last_event_id: str | None
    rag_citations: list[str]
    candidate_signal_accepted: bool
