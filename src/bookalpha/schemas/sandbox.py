"""Factor callable and sandbox result contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    import pandas as pd


@runtime_checkable
class ComputeFactorFn(Protocol):
    """Compute a day-close factor signal aligned to the input frame's index."""

    def __call__(self, df: pd.DataFrame) -> pd.Series: ...


class ASTMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    ast_nodes: int = Field(ge=0)
    max_depth: int = Field(ge=0)
    num_constants: int = Field(ge=0)
    edit_distance: int | None = Field(default=None, ge=0)
    constant_only_change: bool = False
    ast_dist_to_source: int | None = Field(default=None, ge=0)
    violations: list[str] = Field(default_factory=list)


class DynamicCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    truncation_passed: bool
    perturbation_passed: bool
    sample_instruments: int = Field(ge=1)
    sample_dates: int = Field(ge=1)
    split_date: str | None = None
    first_divergent_date: str | None = None
    max_abs_diff: float | None = None
    atol: float = 1e-8
    error_message: str | None = None


class HealthCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    index_aligned: bool
    is_numeric: bool
    coverage: float = Field(ge=0.0, le=1.0)
    min_cross_sectional_std: float = Field(ge=0.0)
    nan_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    inf_count: int = Field(default=0, ge=0)
    violations: list[str] = Field(default_factory=list)


class SandboxReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    runtime_seconds: float = Field(ge=0.0)
    timed_out: bool = False
    error_type: str | None = None
    error_message: str | None = None
    traceback: str | None = None
    ast_metrics: ASTMetrics | None = None
    dynamic_check: DynamicCheckResult | None = None
    health_check: HealthCheckResult | None = None
