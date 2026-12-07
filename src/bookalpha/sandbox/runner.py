"""Interfaces for factor execution and output validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from bookalpha.config import EvolutionConfig
    from bookalpha.schemas import DynamicCheckResult, HealthCheckResult, SandboxReport


def run_dynamic_leakage_check(
    code: str,
    df_sample: pd.DataFrame,
    *,
    split_date: str | None = None,
    atol: float = 1e-8,
) -> DynamicCheckResult:
    raise NotImplementedError(
        "bookalpha.sandbox.runner.run_dynamic_leakage_check is not implemented yet "
        "(planned for M3)."
    )


def check_output_health(
    series: pd.Series,
    expected_index: pd.Index,
    *,
    min_coverage: float = 0.70,
    min_cross_sectional_std: float = 1e-8,
) -> HealthCheckResult:
    raise NotImplementedError(
        "bookalpha.sandbox.runner.check_output_health is not implemented yet (planned for M3)."
    )


def execute_factor_in_sandbox(
    code: str,
    df: pd.DataFrame,
    *,
    config: EvolutionConfig | None = None,
    parent_code: str | None = None,
) -> tuple[pd.Series | None, SandboxReport]:
    raise NotImplementedError(
        "bookalpha.sandbox.runner.execute_factor_in_sandbox is not implemented yet "
        "(planned for M3)."
    )
