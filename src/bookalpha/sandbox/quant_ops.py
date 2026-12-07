"""Interfaces for causal time-series and cross-sectional factor operators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

TS_OPERATORS: Final[tuple[str, ...]] = (
    "ts_delay",
    "ts_delta",
    "ts_mean",
    "ts_std",
    "ts_rank",
    "ts_zscore",
    "ts_corr",
    "ts_cov",
    "ts_beta",
    "ts_skew",
    "ts_kurt",
    "ts_decay_linear",
    "ts_ema",
    "ts_ols_resid",
    "ts_max",
    "ts_min",
    "ts_argmax",
    "frac_diff",
)

CS_OPERATORS: Final[tuple[str, ...]] = (
    "cs_rank",
    "cs_zscore",
    "cs_demean",
    "cs_weighted_mean",
    "cs_winsorize_mad",
    "cs_group_demean",
    "cs_group_weighted_mean",
    "cs_group_rank",
    "cs_neutralize",
    "cs_resid",
)

__all__ = [
    "CS_OPERATORS",
    "TS_OPERATORS",
    "cs_demean",
    "cs_group_demean",
    "cs_group_rank",
    "cs_group_weighted_mean",
    "cs_neutralize",
    "cs_rank",
    "cs_resid",
    "cs_weighted_mean",
    "cs_winsorize_mad",
    "cs_zscore",
    "frac_diff",
    "ts_argmax",
    "ts_beta",
    "ts_corr",
    "ts_cov",
    "ts_decay_linear",
    "ts_delay",
    "ts_delta",
    "ts_ema",
    "ts_kurt",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_ols_resid",
    "ts_rank",
    "ts_skew",
    "ts_std",
    "ts_zscore",
]


def ts_delay(s: pd.Series, d: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_delay is not implemented yet (planned for M3)."
    )


def ts_delta(s: pd.Series, d: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_delta is not implemented yet (planned for M3)."
    )


def ts_mean(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_mean is not implemented yet (planned for M3)."
    )


def ts_std(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_std is not implemented yet (planned for M3)."
    )


def ts_rank(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_rank is not implemented yet (planned for M3)."
    )


def ts_zscore(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_zscore is not implemented yet (planned for M3)."
    )


def ts_corr(x: pd.Series, y: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_corr is not implemented yet (planned for M3)."
    )


def ts_cov(x: pd.Series, y: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_cov is not implemented yet (planned for M3)."
    )


def ts_beta(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_beta is not implemented yet (planned for M3)."
    )


def ts_skew(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_skew is not implemented yet (planned for M3)."
    )


def ts_kurt(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_kurt is not implemented yet (planned for M3)."
    )


def ts_decay_linear(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_decay_linear is not implemented yet (planned for M3)."
    )


def ts_ema(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_ema is not implemented yet (planned for M3)."
    )


def ts_ols_resid(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_ols_resid is not implemented yet (planned for M3)."
    )


def ts_max(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_max is not implemented yet (planned for M3)."
    )


def ts_min(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_min is not implemented yet (planned for M3)."
    )


def ts_argmax(s: pd.Series, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.ts_argmax is not implemented yet (planned for M3)."
    )


def frac_diff(s: pd.Series, d: float, window: int) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.frac_diff is not implemented yet (planned for M3)."
    )


def cs_rank(s: pd.Series) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_rank is not implemented yet (planned for M3)."
    )


def cs_zscore(s: pd.Series) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_zscore is not implemented yet (planned for M3)."
    )


def cs_demean(s: pd.Series) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_demean is not implemented yet (planned for M3)."
    )


def cs_weighted_mean(s: pd.Series, weight: pd.Series) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_weighted_mean is not implemented yet (planned for M3)."
    )


def cs_winsorize_mad(s: pd.Series, n: float = 3.0) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_winsorize_mad is not implemented yet (planned for M3)."
    )


def cs_group_demean(s: pd.Series, industry: pd.Series) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_group_demean is not implemented yet (planned for M3)."
    )


def cs_group_weighted_mean(s: pd.Series, industry: pd.Series, weight: pd.Series) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_group_weighted_mean is not implemented yet "
        "(planned for M3)."
    )


def cs_group_rank(s: pd.Series, industry: pd.Series) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_group_rank is not implemented yet (planned for M3)."
    )


def cs_neutralize(
    s: pd.Series,
    industry: pd.Series,
    log_mcap: pd.Series,
    extra_exposures: pd.DataFrame | Sequence[pd.Series] | None = None,
) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_neutralize is not implemented yet (planned for M3)."
    )


def cs_resid(y: pd.Series, x: pd.Series) -> pd.Series:
    raise NotImplementedError(
        "bookalpha.sandbox.quant_ops.cs_resid is not implemented yet (planned for M3)."
    )
