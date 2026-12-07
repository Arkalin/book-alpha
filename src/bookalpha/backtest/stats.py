"""Interfaces for backtest significance and robustness statistics."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def compute_bh_fdr(p_values: Sequence[float], *, alpha: float = 0.05) -> list[bool]:
    raise NotImplementedError(
        "bookalpha.backtest.stats.compute_bh_fdr is not implemented yet (planned for M1)."
    )


def compute_deflated_sharpe_ratio(
    sharpe: float,
    *,
    num_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    raise NotImplementedError(
        "bookalpha.backtest.stats.compute_deflated_sharpe_ratio is not implemented yet "
        "(planned for M1)."
    )
