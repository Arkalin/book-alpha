"""Daily, split-local factor and portfolio statistics for Qlib reports."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bookalpha.schemas import DailyPoint, PeriodMetrics, SplitMode

TRADING_DAYS = 252


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def _ratio(mean: float, denominator: float) -> float | None:
    return _finite(mean / denominator) if denominator > 0 else None


def _cross_sectional_corr(pairs: pd.DataFrame) -> pd.Series:
    centered = pairs - pairs.groupby(level="datetime").transform("mean")
    norm = (centered**2).groupby(level="datetime").sum()
    covariance = (centered["score"] * centered["label"]).groupby(level="datetime").sum()
    scale = (norm["score"] * norm["label"]) ** 0.5
    return covariance.div(scale.where(scale > 0))


def _score_pairs(scores: pd.Series, labels: pd.Series) -> pd.DataFrame:
    pairs = pd.concat({"score": scores, "label": labels}, axis=1).astype("float64")
    return pairs.replace([np.inf, -np.inf], np.nan).dropna()


def daily_rank_ic(scores: pd.Series, labels: pd.Series) -> pd.Series:
    """Return each available daily cross-sectional Spearman correlation."""
    ranks = _score_pairs(scores, labels).groupby(level="datetime").rank()
    return _cross_sectional_corr(ranks).dropna().clip(-1.0, 1.0)


def factor_metrics(scores: pd.Series, labels: pd.Series, horizon: int) -> dict[str, float | None]:
    pairs = _score_pairs(scores, labels)
    ranks = pairs.groupby(level="datetime").rank()
    ic = _cross_sectional_corr(pairs)
    rank_ic = _cross_sectional_corr(ranks)
    result = {
        "ic": _finite(ic.mean()),
        "icir": _ratio(ic.mean(), ic.std()),
        "rank_ic": _finite(rank_ic.mean()),
        "rank_icir": _ratio(rank_ic.mean(), rank_ic.std()),
    }
    sizes = pairs["score"].groupby(level="datetime").transform("size")
    for count in (5, 10):
        # Keep ties together. Require all portfolios on a day so that every
        # group mean is based on the same set of cross sections.
        bins = ((ranks["score"] - 1) * count // sizes).astype(int)
        returns = pairs["label"].groupby([bins.index.get_level_values("datetime"), bins]).mean()
        portfolios = returns.unstack().reindex(columns=range(count)).dropna()
        monotonicity = None
        if not portfolios.empty:
            means = portfolios.mean()
            if means.nunique() > 1:
                monotonicity = _finite(means.rank().corr(pd.Series(range(count), dtype=float)))
        result[f"quantile_{count}_monotonicity"] = monotonicity
        if count == 5:
            # These overlapping h-day forward returns are a predictive diagnostic.
            # Annualize their mean spread arithmetically at 252/h, before costs.
            spread = portfolios[count - 1] - portfolios[0]
            result["long_short_annual_return"] = _finite(spread.mean() * TRADING_DAYS / horizon)
    return result


def period_report(
    report: pd.DataFrame,
    scores: pd.Series,
    labels: pd.Series,
    split: SplitMode,
    horizon: int,
) -> tuple[PeriodMetrics, list[DailyPoint]]:
    """Qlib's return is gross; its cost and turnover share the prior NAV denominator."""
    if split == SplitMode.EVOLUTION:
        raise ValueError("Metrics require a single Train, Valid or Test period")
    if report.empty or not np.isfinite(report[["return", "cost", "bench", "turnover"]]).all().all():
        raise ValueError("Qlib returned an empty report or non-finite daily observations")
    net = report["return"] - report["cost"]
    bench = report["bench"]
    if (net <= -1).any() or (bench <= -1).any():
        raise ValueError("Portfolio and benchmark wealth must stay positive")
    excess = net - bench
    nav = (1 + net).cumprod()
    benchmark_nav = (1 + bench).cumprod()
    relative = nav / benchmark_nav
    drawdown = nav / nav.cummax().clip(lower=1.0) - 1
    annual = float(np.expm1(np.log1p(net).mean() * TRADING_DAYS))
    metrics = PeriodMetrics(
        **factor_metrics(scores, labels, horizon),
        annual_return=annual,
        excess_annual_return=_finite(np.expm1(np.log(relative.iloc[-1]) * TRADING_DAYS / len(net))),
        information_ratio=_ratio(excess.mean() * np.sqrt(TRADING_DAYS), excess.std()),
        sharpe=_ratio(net.mean() * np.sqrt(TRADING_DAYS), net.std()),
        max_drawdown=drawdown.min(),
        excess_max_drawdown=(relative / relative.cummax().clip(lower=1.0) - 1).min(),
        calmar=_ratio(annual, -drawdown.min()),
        daily_turnover=report["turnover"].mean(),
    )
    points = [
        DailyPoint(
            trading_date=day.date(),
            split=split,
            nav=value,
            benchmark_nav=benchmark,
            excess_return=day_excess,
            drawdown=dd,
            turnover=turnover,
        )
        for day, value, benchmark, day_excess, dd, turnover in zip(
            report.index, nav, benchmark_nav, excess, drawdown, report["turnover"], strict=True
        )
    ]
    return metrics, points
