"""Interfaces for factor diagnosis, scoring, and acceptance."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bookalpha.schemas import SplitMode

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd

    from bookalpha.config import EvolutionConfig, ExperimentConfig
    from bookalpha.schemas import (
        DecaySymptom,
        DiagnosisReport,
        FitnessBreakdown,
        GateResult,
        SandboxReport,
    )


class FactorEvaluator:
    def __init__(
        self, config: ExperimentConfig, *, mode: SplitMode = SplitMode.EVOLUTION
    ) -> None:
        self.config = config
        self.mode = mode

    def evaluate(
        self,
        factor: pd.Series,
        df: pd.DataFrame,
        labels: Mapping[int, pd.Series],
        *,
        factor_id: str | None = None,
        pool_factors: Mapping[str, pd.Series] | None = None,
        alpha158_factors: Mapping[str, pd.Series] | None = None,
        sandbox_report: SandboxReport | None = None,
    ) -> DiagnosisReport:
        raise NotImplementedError(
            "bookalpha.diagnostics.engine.FactorEvaluator.evaluate is not implemented yet "
            "(planned for M3)."
        )


def diagnose_factor(
    factor: pd.Series,
    df: pd.DataFrame,
    labels: Mapping[int, pd.Series],
    config: ExperimentConfig,
    *,
    factor_id: str | None = None,
    sandbox_report: SandboxReport | None = None,
) -> DiagnosisReport:
    raise NotImplementedError(
        "bookalpha.diagnostics.engine.diagnose_factor is not implemented yet (planned for M3)."
    )


def classify_decay_symptoms(
    report: DiagnosisReport, config: EvolutionConfig
) -> list[DecaySymptom]:
    raise NotImplementedError(
        "bookalpha.diagnostics.engine.classify_decay_symptoms is not implemented yet "
        "(planned for M3)."
    )


def compute_fitness_score(
    report: DiagnosisReport, config: EvolutionConfig
) -> FitnessBreakdown:
    raise NotImplementedError(
        "bookalpha.diagnostics.engine.compute_fitness_score is not implemented yet "
        "(planned for M3)."
    )


def evaluate_accept_gate(report: DiagnosisReport, config: EvolutionConfig) -> GateResult:
    raise NotImplementedError(
        "bookalpha.diagnostics.engine.evaluate_accept_gate is not implemented yet (planned for M3)."
    )
