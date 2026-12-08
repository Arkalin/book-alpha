"""Causal operators on unique sorted (datetime, instrument) panels.

Windows require complete finite observations. TS statistics use sample variance;
CS z-scores use population variance. Missing/degenerate results stay NaN. All
operators preserve the exact input index; operands never silently realign.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Integral, Real
from typing import Final

import numpy as np
import pandas as pd
from scipy import stats

TS_OPERATORS: Final[tuple[str, ...]] = (
    "ts_trading_day_index",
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
    "cs_median",
    "cs_weighted_mean",
    "cs_winsorize_mad",
    "cs_group_demean",
    "cs_group_median",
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
    "cs_group_median",
    "cs_group_rank",
    "cs_group_weighted_mean",
    "cs_median",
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
    "ts_trading_day_index",
    "ts_zscore",
]


def _index(s: pd.Series) -> None:
    if not isinstance(s, pd.Series):
        raise ValueError("Expected a Series")
    idx = s.index
    if (
        not isinstance(idx, pd.MultiIndex)
        or idx.nlevels != 2
        or idx.names != ["datetime", "instrument"]
        or not idx.is_unique
        or not idx.is_monotonic_increasing
        or idx.to_frame(index=False).isna().any().any()
    ):
        raise ValueError("Expected unique ascending (datetime, instrument) index")
    if not isinstance(idx.get_level_values("datetime"), pd.DatetimeIndex):
        raise ValueError("datetime index must contain timestamps")


def _numeric(s: pd.Series) -> pd.Series:
    _index(s)
    if not pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_complex_dtype(s.dtype):
        raise ValueError("Expected real numeric Series")
    return s.astype(float).replace([np.inf, -np.inf], np.nan)


def _aligned(s: pd.Series, other: pd.Series) -> None:
    _index(other)
    if not s.index.equals(other.index):
        raise ValueError("Misaligned input index")


def _integer(value: int, *, zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < (0 if zero else 1):
        raise ValueError("Expected a nonnegative delay or positive integer window")
    return int(value)


def _rolling(s: pd.Series, window: int, method: str) -> pd.Series:
    values = _numeric(s)
    window = _integer(window)
    return values.groupby(level="instrument").transform(
        lambda x: getattr(x.rolling(window, min_periods=window), method)()
    )


def _apply(s: pd.Series, window: int, fn: Callable[[np.ndarray], float]) -> pd.Series:
    values = _numeric(s)
    window = _integer(window)
    return values.groupby(level="instrument").transform(
        lambda x: x.rolling(window, min_periods=window).apply(fn, raw=True)
    )


def ts_trading_day_index(s: pd.Series) -> pd.Series:
    """Broadcast the zero-based ordinal of each observed panel date, ignoring values."""
    _index(s)
    days = s.index.get_level_values("datetime")
    # First occurrences are chronological, so appending later dates cannot renumber the prefix.
    return pd.Series(days.unique().get_indexer(days), index=s.index, name=s.name, dtype=float)


def ts_delay(s: pd.Series, d: int) -> pd.Series:
    """Shift each security by d past observations; zero is the identity."""
    return _numeric(s).groupby(level="instrument").shift(_integer(d, zero=True))


def ts_delta(s: pd.Series, d: int) -> pd.Series:
    """Current value minus its security-local lag."""
    return _numeric(s) - ts_delay(s, d)


def ts_mean(s: pd.Series, window: int) -> pd.Series:
    """Trailing arithmetic mean, requiring a complete finite window."""
    return _rolling(s, window, "mean")


def ts_std(s: pd.Series, window: int) -> pd.Series:
    """Trailing sample standard deviation (ddof=1)."""
    return _rolling(s, window, "std")


def ts_rank(s: pd.Series, window: int) -> pd.Series:
    """Average tied percentile rank of the current trailing observation."""
    return _apply(s, window, lambda a: float((sum(a < a[-1]) + (sum(a == a[-1]) + 1) / 2) / len(a)))


def ts_zscore(s: pd.Series, window: int) -> pd.Series:
    """Trailing sample z-score; a constant window produces NaN."""
    return (_numeric(s) - ts_mean(s, window)) / ts_std(s, window).replace(0, np.nan)


def _pair(x: pd.Series, y: pd.Series, window: int, correlation: bool) -> pd.Series:
    x, y = _numeric(x), _numeric(y)
    _aligned(x, y)
    window = _integer(window)
    result = pd.Series(np.nan, index=x.index, name=x.name)
    for positions in x.groupby(level="instrument").indices.values():
        a, b = x.iloc[positions], y.iloc[positions]
        rolling = a.rolling(window, min_periods=window)
        result.iloc[positions] = (rolling.corr(b) if correlation else rolling.cov(b)).to_numpy()
    return result.replace([np.inf, -np.inf], np.nan)


def ts_corr(x: pd.Series, y: pd.Series, window: int) -> pd.Series:
    """Paired trailing Pearson correlation within each security."""
    return _pair(x, y, window, True)


def ts_cov(x: pd.Series, y: pd.Series, window: int) -> pd.Series:
    """Paired trailing sample covariance within each security."""
    return _pair(x, y, window, False)


def ts_beta(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    """Slope of y on x with an intercept in each trailing window."""
    return ts_cov(y, x, window) / ts_std(x, window).pow(2).replace(0, np.nan)


def ts_skew(s: pd.Series, window: int) -> pd.Series:
    """Unbiased sample skewness; constant/short windows are missing."""
    return _apply(
        s,
        window,
        lambda a: (
            float(stats.skew(a, bias=False)) if len(a) >= 3 and np.ptp(a) > 0 else float("nan")
        ),
    )


def ts_kurt(s: pd.Series, window: int) -> pd.Series:
    """Unbiased sample excess kurtosis; constant/short windows are missing."""
    return _apply(
        s,
        window,
        lambda a: (
            float(stats.kurtosis(a, bias=False)) if len(a) >= 4 and np.ptp(a) > 0 else float("nan")
        ),
    )


def ts_decay_linear(s: pd.Series, window: int) -> pd.Series:
    """Trailing weighted mean with weights 1..window, newest largest."""
    window = _integer(window)
    weights = np.arange(1, window + 1, dtype=float)
    return _apply(s, window, lambda a: float(np.dot(a, weights) / weights.sum()))


def ts_ema(s: pd.Series, window: int) -> pd.Series:
    """Recursive EMA (alpha=2/(window+1)); restart after missing observations."""
    values = _numeric(s)
    window = _integer(window)

    def calculate(x: pd.Series) -> pd.Series:
        segments = x.isna().cumsum()
        return (
            x.groupby(segments)
            .transform(lambda a: a.ewm(span=window, adjust=False, min_periods=window).mean())
            .where(x.notna())
        )

    return values.groupby(level="instrument").transform(calculate)


def ts_ols_resid(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    """Current residual from trailing y-on-x OLS with an intercept."""
    beta = ts_beta(y, x, window)
    return (_numeric(y) - ts_mean(y, window)) - beta * (_numeric(x) - ts_mean(x, window))


def ts_max(s: pd.Series, window: int) -> pd.Series:
    """Maximum of a complete trailing window."""
    return _rolling(s, window, "max")


def ts_min(s: pd.Series, window: int) -> pd.Series:
    """Minimum of a complete trailing window."""
    return _rolling(s, window, "min")


def ts_argmax(s: pd.Series, window: int) -> pd.Series:
    """Oldest-based zero-indexed maximum position; ties select newest."""
    return _apply(s, window, lambda a: float(len(a) - 1 - np.argmax(a[::-1])))


def frac_diff(s: pd.Series, d: float, window: int) -> pd.Series:
    """Finite trailing fractional difference with binomial weights; d=0 is identity."""
    window = _integer(window)
    if isinstance(d, bool) or not isinstance(d, Real) or not np.isfinite(d) or d < 0:
        raise ValueError("Fractional order must be finite and nonnegative")
    if d == 0:
        return _numeric(s)
    weights = np.ones(window)
    for k in range(1, window):
        weights[k] = -weights[k - 1] * (d - k + 1) / k
    return _apply(s, window, lambda a: float(np.dot(a[::-1], weights)))


def cs_rank(s: pd.Series) -> pd.Series:
    """Same-date percentile rank with average ties."""
    return _numeric(s).groupby(level="datetime").rank(method="average", pct=True)


def cs_zscore(s: pd.Series) -> pd.Series:
    """Same-date population z-score; singleton/constant groups are missing."""
    values = _numeric(s)
    groups = values.groupby(level="datetime")
    return (values - groups.transform("mean")) / groups.transform("std", ddof=0).replace(0, np.nan)


def cs_demean(s: pd.Series) -> pd.Series:
    """Subtract the same-date finite cross-sectional mean."""
    values = _numeric(s)
    return values - values.groupby(level="datetime").transform("mean")


def _median(values: pd.Series, keys: list[pd.Index | pd.Series]) -> pd.Series:
    result = values.groupby(keys, dropna=True, observed=True).transform("median")
    overflow = np.isinf(result)
    if overflow.any():
        # Pandas can add the two central values before halving an even-sized group.
        halved = (values * 0.5).groupby(keys, dropna=True, observed=True).transform("median")
        result = result.mask(overflow, halved * 2)
    return result


def cs_median(s: pd.Series) -> pd.Series:
    """Broadcast the median of finite values to all rows on the same date."""
    values = _numeric(s)
    return _median(values, [values.index.get_level_values("datetime")])


def _weighted(s: pd.Series, weight: pd.Series, industry: pd.Series | None = None) -> pd.Series:
    values, weights = _numeric(s), _numeric(weight)
    _aligned(values, weights)
    if (weights < 0).any():
        raise ValueError("Negative weights are forbidden")
    keys = [values.index.get_level_values("datetime")]
    if industry is not None:
        _aligned(values, industry)
        keys.append(industry)
    valid = values.notna() & weights.notna()
    numerator = (values * weights).where(valid).groupby(keys).transform("sum", min_count=1)
    denominator = weights.where(valid).groupby(keys).transform("sum", min_count=1)
    return (numerator / denominator.replace(0, np.nan)).where(valid)


def cs_weighted_mean(s: pd.Series, weight: pd.Series) -> pd.Series:
    """Broadcast a same-date weighted mean to valid signal/weight rows."""
    return _weighted(s, weight)


def cs_winsorize_mad(s: pd.Series, n: float = 3.0) -> pd.Series:
    """Clip to median +/- n*1.4826*MAD within each date; zero MAD leaves values."""
    if isinstance(n, bool) or not isinstance(n, Real) or not np.isfinite(n) or n <= 0:
        raise ValueError("MAD multiplier must be finite and positive")
    values = _numeric(s)
    center = values.groupby(level="datetime").transform("median")
    mad = (values - center).abs().groupby(level="datetime").transform("median")
    clipped = values.clip(center - n * 1.4826 * mad, center + n * 1.4826 * mad)
    return clipped.where(mad > 0, values)


def cs_group_demean(s: pd.Series, industry: pd.Series) -> pd.Series:
    """Subtract the finite mean within the same date and industry."""
    values = _numeric(s)
    _aligned(values, industry)
    return values - values.groupby([values.index.get_level_values("datetime"), industry]).transform(
        "mean"
    )


def cs_group_median(s: pd.Series, group: pd.Series) -> pd.Series:
    """Broadcast the finite median within the same date and group; missing keys stay NaN."""
    values = _numeric(s)
    _aligned(values, group)
    return _median(values, [values.index.get_level_values("datetime"), group])


def cs_group_weighted_mean(s: pd.Series, industry: pd.Series, weight: pd.Series) -> pd.Series:
    """Broadcast the same-date, same-industry weighted mean to valid rows."""
    return _weighted(s, weight, industry)


def cs_group_rank(s: pd.Series, industry: pd.Series) -> pd.Series:
    """Average tied percentile rank within each date and industry."""
    values = _numeric(s)
    _aligned(values, industry)
    return values.groupby([values.index.get_level_values("datetime"), industry]).rank(pct=True)


def _residual(
    s: pd.Series, exposures: pd.DataFrame, industry: pd.Series | None, *, min_residual_dof: int = 0
) -> pd.Series:
    values = _numeric(s)
    if not exposures.index.equals(values.index):
        raise ValueError("Misaligned exposure index")
    if industry is not None:
        _aligned(values, industry)
    result = pd.Series(np.nan, index=values.index, name=values.name)
    for positions in values.groupby(level="datetime").indices.values():
        y = values.iloc[positions]
        x = exposures.iloc[positions].astype(float).replace([np.inf, -np.inf], np.nan)
        valid = y.notna() & x.notna().all(axis=1)
        if industry is not None:
            group = industry.iloc[positions]
            valid &= group.notna()
            x = pd.concat([x, pd.get_dummies(group, dtype=float)], axis=1)
        x = x.loc[valid]
        if x.empty:
            continue
        design = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])
        observed = y.loc[valid].to_numpy()
        coefficients, _, rank, _ = np.linalg.lstsq(design, observed, rcond=None)
        if len(observed) - rank < min_residual_dof:
            continue
        residual = observed - design @ coefficients
        # Remove floating-point regression noise rather than manufacturing a residual rank.
        residual[np.abs(residual) <= 1e-12 * max(1.0, float(np.max(np.abs(observed))))] = 0
        result.loc[x.index] = residual
    return result


def cs_neutralize(
    s: pd.Series,
    industry: pd.Series,
    log_mcap: pd.Series,
    extra_exposures: pd.DataFrame | Sequence[pd.Series] | None = None,
) -> pd.Series:
    """Date-local OLS residual on intercept, industries, log size and optional exposures."""
    values = _numeric(s)
    _aligned(values, log_mcap)
    exposures = _numeric(log_mcap).to_frame("log_mcap")
    if extra_exposures is not None:
        if isinstance(extra_exposures, pd.DataFrame):
            if not extra_exposures.index.equals(values.index):
                raise ValueError("Misaligned exposure index")
            columns = [extra_exposures.iloc[:, i] for i in range(extra_exposures.shape[1])]
        else:
            columns = list(extra_exposures)
        validated = []
        for column in columns:
            _aligned(values, column)
            validated.append(_numeric(column))
        if validated:
            exposures = pd.concat([exposures, *validated], axis=1)
    return _residual(values, exposures, industry)


def cs_resid(y: pd.Series, x: pd.Series) -> pd.Series:
    """Same-date residual from y regressed on x and an intercept."""
    values, explanatory = _numeric(y), _numeric(x)
    _aligned(values, explanatory)
    return _residual(values, explanatory.to_frame("x"), None)
