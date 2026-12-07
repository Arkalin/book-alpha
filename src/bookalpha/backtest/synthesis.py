"""Interface for combining factors into a backtest signal."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd

    from bookalpha.config import BacktestConfig
    from bookalpha.schemas import SynthesisMode


def synthesize_factors(
    factors: Mapping[str, pd.Series],
    labels: pd.Series,
    *,
    mode: SynthesisMode,
    config: BacktestConfig,
    alpha158: pd.DataFrame | None = None,
) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.backtest.synthesis.synthesize_factors is not implemented yet (planned for M1)."
    )
