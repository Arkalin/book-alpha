"""Request and response models specific to the M5 dashboard backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bookalpha.schemas import (
    EvolutionNode,
    RunManifest,
    SynthesisMode,
    UsageSummary,
)


class TreeEdge(BaseModel):
    """Directed parent-to-child lineage edge in the evolution tree."""

    model_config = ConfigDict(extra="forbid")

    source: str
    target: str


class EvolutionTreeResponse(BaseModel):
    """v1 evolution tree payload: nodes plus parent-to-child edges."""

    model_config = ConfigDict(extra="forbid")

    nodes: list[EvolutionNode] = Field(default_factory=list)
    edges: list[TreeEdge] = Field(default_factory=list)


class BacktestHighlight(BaseModel):
    """Compact cross-split backtest metrics for overview comparison tables."""

    model_config = ConfigDict(extra="forbid")

    universe: str
    synthesis_mode: SynthesisMode
    train_rank_ic: float | None = None
    valid_rank_ic: float | None = None
    test_rank_ic: float | None = None
    valid_sharpe: float | None = None
    test_sharpe: float | None = None
    valid_annual_return: float | None = None
    test_annual_return: float | None = None
    valid_excess_annual_return: float | None = None
    test_excess_annual_return: float | None = None
    valid_max_drawdown: float | None = None
    test_max_drawdown: float | None = None
    valid_daily_turnover: float | None = None
    test_daily_turnover: float | None = None
    has_test: bool = False


class NoveltyOverview(BaseModel):
    """Distribution summary of originality metrics across evaluated nodes."""

    model_config = ConfigDict(extra="forbid")

    count_with_alpha158_corr: int = Field(default=0, ge=0)
    mean_max_corr_alpha158: float | None = None
    median_max_corr_alpha158: float | None = None
    max_corr_alpha158_values: list[float] = Field(default_factory=list)
    ast_dist_to_source_values: list[int] = Field(default_factory=list)


class ExperimentOverviewResponse(BaseModel):
    """Aggregated read-only overview of one experiment directory."""

    model_config = ConfigDict(extra="forbid")

    manifest: RunManifest
    usage: UsageSummary
    total_nodes: int = Field(default=0, ge=0)
    accepted_count: int = Field(default=0, ge=0)
    acceptance_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    status_counts: dict[str, int] = Field(default_factory=dict)
    derivation_type_counts: dict[str, int] = Field(default_factory=dict)
    derivation_accepted_counts: dict[str, int] = Field(default_factory=dict)
    reject_reason_counts: dict[str, int] = Field(default_factory=dict)
    symptom_counts: dict[str, int] = Field(default_factory=dict)
    novelty: NoveltyOverview = Field(default_factory=NoveltyOverview)
    backtest_highlights: list[BacktestHighlight] = Field(default_factory=list)
    chapter_count: int = Field(default=0, ge=0)
    event_count: int = Field(default=0, ge=0)
    has_events: bool = False


class DemoRunRequest(BaseModel):
    """Parameters for launching a live demo or offline event replay."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(default="", max_length=200)
    mode: Literal["auto", "live", "replay"] = "auto"
    source_exp_id: str | None = None
    max_iterations: int = Field(default=2, ge=1, le=5)
    replay_interval_ms: int | None = Field(default=None, ge=0, le=5000)


class DemoRunResponse(BaseModel):
    """Task handle returned by POST /api/demo/run."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    mode: Literal["live", "replay"]
    source_exp_id: str | None = None
    fallback_reason: str | None = None


class DemoCompletion(BaseModel):
    """Terminal SSE frame, distinct from the run_status events in replayed history."""

    status: Literal["completed", "failed"]
    message: str


class ChunkExcerptItem(BaseModel):
    """One verifiable source chunk returned from the RAG chapter context."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    book: str
    chapter: str
    page: int | None = Field(ge=1)
    citation: str | None = None
    mechanism_summary: str
    text: str
    has_formula: bool = False


class RagChunkResponse(BaseModel):
    """Verifiable book excerpt resolved by chunk_id, or explicit unavailable state."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    available: bool
    book: str | None = None
    chapter: str | None = None
    page: int | None = None
    citation: str | None = None
    mechanism_summary: str | None = None
    raw_text: str | None = None
    has_formula: bool = False
    previous_chunks: list[ChunkExcerptItem] = Field(default_factory=list)
    next_chunks: list[ChunkExcerptItem] = Field(default_factory=list)
    unavailable_reason: str | None = None
