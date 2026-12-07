"""Scripted M3 responses. Never execute supplied Python, even in a test."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from bookalpha.config import EvolutionConfig, ExperimentConfig
from bookalpha.schemas import DecaySymptom, DiagnosisReport, SandboxReport, SplitMode

from .diagnosis import sample_diagnosis_report

SPREAD = 'def compute_factor(df):\n    return df["close"] - df["vwap"]'
SCALED = 'def compute_factor(df):\n    return (df["close"] - df["vwap"]) / df["open"]'
LOOKAHEAD = 'def compute_factor(df):\n    return df["close"].shift(-1)'


def execute_factor_in_sandbox(
    code: str,
    df: pd.DataFrame,
    *,
    config: EvolutionConfig | None = None,
    parent_code: str | None = None,
) -> tuple[pd.Series | None, SandboxReport]:
    if code not in (SPREAD, SCALED):
        return None, SandboxReport(
            passed=False,
            runtime_seconds=0.0,
            error_type="Lookahead" if code == LOOKAHEAD else "UnknownFixture",
            error_message="Only predefined causal examples are supported.",
        )
    signal = df["close"] - df["vwap"]
    if code == SCALED:
        signal = signal / df["open"]
    return signal, SandboxReport(passed=True, runtime_seconds=0.0)


class FactorEvaluator:
    def __init__(self, config: ExperimentConfig, *, mode: SplitMode = SplitMode.EVOLUTION) -> None:
        if mode != SplitMode.EVOLUTION:
            raise ValueError("Demo diagnosis requires Train + Valid")
        self.config = config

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
        if sandbox_report and not sandbox_report.passed:
            raise ValueError("Cannot diagnose a failed sandbox result")
        if self.config.base.labels.primary_horizon not in labels:
            raise ValueError("Missing primary horizon")
        for series in [
            factor,
            *labels.values(),
            *(pool_factors or {}).values(),
            *(alpha158_factors or {}).values(),
        ]:
            if not series.index.equals(df.index):
                raise ValueError("Misaligned input index")
        report = sample_diagnosis_report()
        report.factor_id = factor_id
        report.primary_horizon = self.config.base.labels.primary_horizon
        report.decay_symptoms.append(DecaySymptom.HIGH_REDUNDANCY)
        if factor.equals((df.close - df.vwap) / df.open):
            report.gate.passed = report.gate.redundancy_passed = True
            report.gate.reasons = []
            report.novelty.max_pool_corr = 0.35
            report.fitness.correlation_penalty = 0.0
            report.fitness.total_score = 0.137
            report.decay_symptoms.remove(DecaySymptom.HIGH_REDUNDANCY)
            report.summary = "Synthetic scaled spread passed the example gate."
        return report


def diagnose_factor(
    factor: pd.Series,
    df: pd.DataFrame,
    labels: Mapping[int, pd.Series],
    config: ExperimentConfig,
    *,
    factor_id: str | None = None,
    sandbox_report: SandboxReport | None = None,
) -> DiagnosisReport:
    return FactorEvaluator(config).evaluate(
        factor, df, labels, factor_id=factor_id, sandbox_report=sandbox_report
    )
