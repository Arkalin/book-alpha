"""Interfaces for Qlib backtests and the Alpha158 baseline."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bookalpha.schemas import SplitMode

if TYPE_CHECKING:
    import pandas as pd

    from bookalpha.config import ExperimentConfig
    from bookalpha.schemas import BacktestSummary, SynthesisMode


def run_qlib_backtest(
    signal: pd.Series,
    *,
    exp_id: str,
    universe: str,
    synthesis_mode: SynthesisMode,
    config: ExperimentConfig,
    split_mode: SplitMode = SplitMode.EVOLUTION,
) -> BacktestSummary:
    raise NotImplementedError(
        "bookalpha.backtest.runner.run_qlib_backtest is not implemented yet (planned for M1)."
    )


def run_alpha158_baseline(
    config: ExperimentConfig,
    *,
    exp_id: str,
    universe: str,
    split_mode: SplitMode = SplitMode.EVOLUTION,
) -> BacktestSummary:
    raise NotImplementedError(
        "bookalpha.backtest.runner.run_alpha158_baseline is not implemented yet (planned for M1)."
    )
