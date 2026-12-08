"""Agent decisions, evolution lineage, and persisted experiment artifacts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import (
    AgentDecision,
    CriticDecision,
    DecaySymptom,
    DerivationType,
    FactorFamily,
    LibraryType,
    NodeStatus,
    RejectReasonCategory,
)
from .diagnostics import DiagnosisReport, NoveltyMetrics
from .sandbox import SandboxReport


class SourceClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    book: str
    page: int | None = Field(ge=1, description="Copy the source page. For EPUB sources use null.")
    summary: str
    chapter: str | None = None


class CreativeExtension(BaseModel):
    model_config = ConfigDict(extra="forbid")

    delta_from_source: str
    proxy_mapping: str | None = None
    economic_mechanism: str
    formula_latex: str
    expected_failure_modes: list[str] = Field(default_factory=list)


class RevisionExtension(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_symptoms: list[DecaySymptom] = Field(default_factory=list)
    structural_changes: str
    formula_latex: str


class HypothesisSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    factor_family: FactorFamily
    derivation_type: DerivationType
    source_claim: list[SourceClaim] = Field(default_factory=list)
    creative_extension: CreativeExtension

    @model_validator(mode="after")
    def require_source_claim(self) -> HypothesisSpec:
        if self.derivation_type != DerivationType.FIRST_PRINCIPLES and not self.source_claim:
            raise ValueError(
                "source_claim must be non-empty unless derivation_type is 'first_principles'"
            )
        return self


class CriticReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: CriticDecision
    reject_reason_category: RejectReasonCategory
    grounding_feedback: str
    extension_feedback: str
    actionable_suggestions: list[str] = Field(default_factory=list)


class RevisionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: AgentDecision
    base_node_id: str
    attribution_summary: str
    derivation_type: Literal[
        DerivationType.PROXY_ADAPTATION,
        DerivationType.CROSS_SYNTHESIS,
        DerivationType.STRUCTURAL_TWIST,
        DerivationType.FIRST_PRINCIPLES,
    ]
    source_claim: list[SourceClaim] = Field(default_factory=list)
    creative_extension: RevisionExtension | None = None

    @model_validator(mode="after")
    def require_refinement_extension(self) -> RevisionPlan:
        if self.decision is AgentDecision.REFINE and self.creative_extension is None:
            raise ValueError("creative_extension is required for a REFINE decision")
        return self


class EvolutionNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    seed_id: str
    parent_id: str | None = None
    base_node_id: str | None = None
    iteration: int = Field(default=0, ge=0)
    action: AgentDecision | None = None
    reverted_from: str | None = None
    derivation_type: DerivationType
    source_claim: list[SourceClaim] = Field(default_factory=list)
    creative_extension: CreativeExtension | RevisionExtension
    critic_review: CriticReview | None = None
    reject_reason_category: RejectReasonCategory = RejectReasonCategory.NONE
    rag_citations: list[str] = Field(default_factory=list)
    novelty_metrics: NoveltyMetrics | None = None
    code: str | None = None
    code_diff: str | None = None
    sandbox_report: SandboxReport | None = None
    diagnosis: DiagnosisReport | None = None
    fitness_score: float | None = None
    status: NodeStatus = NodeStatus.PENDING
    created_at: datetime | None = None


class ExperienceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_id: str
    exp_id: str | None = None
    node_id: str
    factor_family: FactorFamily
    decay_symptoms: list[DecaySymptom] = Field(default_factory=list)
    revision_type: str
    derivation_type: DerivationType | None = None
    delta_fitness: float
    outcome: NodeStatus
    lesson: str
    created_at: datetime | None = None


class ChapterCoverageEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    library_type: LibraryType
    book: str
    chapter: str
    explored_count: int = Field(default=0, ge=0)
    accepted_count: int = Field(default=0, ge=0)
    acceptance_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class ChapterCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exp_id: str
    entries: list[ChapterCoverageEntry] = Field(default_factory=list)
    updated_at: datetime | None = None


class RunPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["running", "paused", "failed", "completed"]
    budget: int = Field(gt=0)
    evaluated: int = Field(ge=0)

    @model_validator(mode="after")
    def check_budget(self) -> RunPayload:
        if self.evaluated > self.budget:
            raise ValueError("evaluated exceeds budget")
        return self


class RunManifest(RunPayload):
    """Progress at the last durable checkpoint, not a count of generated nodes."""

    schema_version: Literal[1] = 1
    exp_id: str = Field(min_length=1)
    ablation_name: str
    is_mock: bool
    last_event_id: str | None = None
    resume_from_node_id: str | None = None

    @model_validator(mode="after")
    def check_cursor(self) -> RunManifest:
        if self.status == "completed" and self.resume_from_node_id is not None:
            raise ValueError("a completed run cannot have a resume cursor")
        return self


class GateSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    reasons: list[str]


class GatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate: GateSummary


class NodePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: NodeStatus
    evaluated: int = Field(ge=0)


class EventRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1, pattern=r"^[^\r\n\x00]+$")
    exp_id: str
    timestamp: datetime
    stage: str
    event_type: Literal["run_status", "node_status", "gate_evaluated"]
    seed_id: str | None = None
    node_id: str | None = None
    role: str | None = None
    message: str = ""
    payload: RunPayload | NodePayload | GatePayload

    @model_validator(mode="after")
    def match_event(self) -> EventRecord:
        expected = {
            "run_status": RunPayload,
            "node_status": NodePayload,
            "gate_evaluated": GatePayload,
        }
        if not isinstance(self.payload, expected[self.event_type]):
            raise ValueError("event_type does not match payload")
        if self.event_type != "run_status" and not self.node_id:
            raise ValueError("node and gate events require node_id")
        return self


class RoleUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    model: str
    requests: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class UsageSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exp_id: str
    roles: dict[str, RoleUsage] = Field(default_factory=dict)
    total_requests: int = Field(default=0, ge=0)
    total_retries: int = Field(default=0, ge=0)
    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    total_estimated_cost_usd: float = Field(default=0.0, ge=0.0)
