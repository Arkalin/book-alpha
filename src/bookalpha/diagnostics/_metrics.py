"""Finite numerical diagnostics; daily ICIR is deliberately not annualized."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from bookalpha.config import ExperimentConfig
from bookalpha.sandbox import quant_ops as ops
from bookalpha.schemas import (
    DistributionAsymmetryMetrics,
    HorizonDecayMetrics,
    RegimeMetrics,
    SplitDiagnosisMetrics,
    StyleAttributionMetrics,
    TemporalDecayMetrics,
    TurnoverCostMetrics,
)


def daily_corr(
    a: pd.Series, b: pd.Series, *, rank: bool = False, industry: pd.Series | None = None
) -> pd.Series:
    """Date-local correlation with at least three finite, nonconstant pairs."""
    paired = (
        pd.concat([a.rename("x"), b.rename("y")], axis=1)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    keys = [paired.index.get_level_values("datetime")]
    if industry is not None:
        group = industry.reindex(paired.index)
        paired = paired.loc[group.notna()]
        keys = [paired.index.get_level_values("datetime"), group.loc[paired.index]]
    if paired.empty:
        return pd.Series(dtype=float)
    if rank:
        paired = paired.groupby(keys).rank(method="average")
    else:
        # Pearson is scale invariant. Bound intermediate sums for very large or small inputs.
        paired = paired.astype(float)
        scales = paired.abs().groupby(keys).transform("max")
        paired = paired / scales.replace(0, 1)
    groups = paired.groupby(keys)
    centered = paired - groups.transform("mean")
    products = (
        pd.DataFrame(
            {"cross": centered.x * centered.y, "x2": centered.x**2, "y2": centered.y**2},
            index=paired.index,
        )
        .groupby(keys)
        .sum()
    )
    denominator = np.sqrt(products.x2 * products.y2)
    result = (products.cross / denominator.replace(0, np.nan)).clip(-1, 1)
    return result.where(groups.size() >= 3).dropna()


def mean(values: pd.Series) -> float | None:
    finite = values.replace([np.inf, -np.inf], np.nan).dropna()
    return float(finite.mean()) if len(finite) else None


def icir(values: pd.Series) -> float:
    clean = values.replace([np.inf, -np.inf], np.nan).dropna()
    deviation = float(clean.std(ddof=1)) if len(clean) > 1 else 0
    return float(clean.mean() / deviation) if deviation > 1e-12 else 0.0


def _slope(values: pd.Series, window: int) -> float | None:
    rolling = values.rolling(window, min_periods=window).mean()
    valid = rolling.notna()
    if valid.sum() < 2:
        return None
    x = np.arange(len(rolling), dtype=float)[valid]
    y = rolling.loc[valid].to_numpy()
    return float(np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean()))


def market_states(frame: pd.DataFrame) -> pd.DataFrame:
    """Use official CSI300 closes when supplied; retain a labeled offline panel fallback."""
    if "csi300_close" in frame and frame.csi300_close.notna().any():
        market = frame.csi300_close.groupby(level="datetime").first().pct_change(fill_method=None)
    else:
        returns = frame.close / frame.close.groupby(level="instrument").shift(1) - 1
        weights = frame.market_cap.where(frame.market_cap > 0)
        market = ops.cs_weighted_mean(returns, weights).groupby(level="datetime").first()
    trend = (1 + market).rolling(20, min_periods=20).apply(np.prod, raw=True) - 1
    vol = market.rolling(20, min_periods=20).std()
    vol_cutoff = vol.shift(1).rolling(60, min_periods=60).median()
    amount = frame.amount.groupby(level="datetime").sum(min_count=1)
    amount_cutoff = amount.shift(1).rolling(20, min_periods=20).mean()
    result = pd.DataFrame(index=market.index)
    result["trend"] = pd.Series(
        np.select([trend > vol, trend < -vol], ["bull", "bear"], default="sideways"),
        index=market.index,
    ).where(trend.notna())
    result["volatility"] = pd.Series(
        np.where(vol > vol_cutoff, "high", "low"), index=market.index
    ).where(vol.notna() & vol_cutoff.notna())
    result["volume"] = pd.Series(
        np.where(amount > amount_cutoff, "high", "low"), index=market.index
    ).where(amount_cutoff.notna())
    return result


def _regime(ranks: pd.Series, states: pd.DataFrame) -> RegimeMetrics:
    result = {}
    for field, prefix in [("trend", "trend"), ("volatility", "volatility"), ("volume", "volume")]:
        groups = ranks.groupby(states[field].reindex(ranks.index))
        result[prefix + "_rank_ic"] = {
            str(key): float(value.mean()) for key, value in groups if len(value)
        }
        result[prefix + "_rank_icir"] = {
            str(key): icir(value) for key, value in groups if len(value)
        }
    return RegimeMetrics(**result)


def _style(
    signal: pd.Series,
    frame: pd.DataFrame,
    label: pd.Series,
    ranks: pd.Series,
    notes: list[str],
    split: str,
    evidence: dict[str, bool],
) -> StyleAttributionMetrics:
    returns = frame.close / frame.close.groupby(level="instrument").shift(1) - 1
    exposures = pd.DataFrame(
        {
            "volatility_20d": ops.ts_std(returns, 20),
            "turnover_20d": ops.ts_mean(frame.turnover, 20),
            "momentum_20d": frame.close / ops.ts_delay(frame.close, 20) - 1,
        },
        index=frame.index,
    )
    size = np.log(frame.market_cap.where(frame.market_cap > 0))
    covariates = pd.concat([exposures, size.rename("log_market_cap")], axis=1)
    # Use the same finite-row filtering, design matrix and rank as the operator library.
    residual = ops._residual(signal, covariates, frame.industry, min_residual_dof=2)
    residual_ic = daily_corr(residual, label, rank=True)
    evidence[split + "_residual_ic"] = len(residual_ic) >= 2
    if len(residual_ic) < 2:
        notes.append("Missing " + split + " residual IC evidence")
    exposures["log_market_cap"] = size
    style = {
        name: value
        for name in exposures
        if (value := mean(daily_corr(signal, exposures[name]))) is not None
    }
    industry_ic = daily_corr(signal, label, rank=True, industry=frame.industry)
    shares = {}
    if len(industry_ic):
        contributions = industry_ic.groupby(level=1).mean().abs()
        if contributions.sum() > 0:
            shares = {str(k): float(v) for k, v in (contributions / contributions.sum()).items()}
    return StyleAttributionMetrics(
        raw_rank_ic=mean(ranks) or 0,
        resid_rank_ic=mean(residual_ic) or 0,
        raw_rank_icir=icir(ranks),
        resid_rank_icir=icir(residual_ic),
        style_exposures=style,
        industry_ic_shares=shares,
    )


def _performance(returns: list[float]) -> tuple[float | None, float | None]:
    values = np.asarray(returns, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all() or (values <= -1).any():
        return None, None
    growth = float(np.expm1(np.log1p(values).mean() * 252))
    annual = growth if np.isfinite(growth) else None
    deviation = float(values.std(ddof=1))
    sharpe = float(values.mean() / deviation * np.sqrt(252)) if deviation > 1e-12 else None
    return annual, sharpe


def turnover_cost(
    signal: pd.Series,
    frame: pd.DataFrame,
    labels: Mapping[int, pd.Series],
    config: ExperimentConfig,
    primary_ranks: pd.Series,
    notes: list[str],
) -> TurnoverCostMetrics:
    """Daily rebalanced t+1-open estimate; not a Qlib fill or T+1 simulation."""
    strategy = getattr(config.backtest.strategies, config.base.universe.primary)
    costs = config.backtest.costs
    previous: dict[str, float] = {}
    turns = []
    gross = []
    net = []
    one_day = labels.get(1)
    last_return_date = None
    if one_day is not None:
        if not one_day.index.equals(frame.index):
            raise ValueError("Misaligned one-day return index")
        available = np.isfinite(one_day).groupby(level="datetime").any()
        if available.any():
            last_return_date = available.index[available][-1]
            if last_return_date < frame.index.get_level_values("datetime").max():
                notes.append(
                    "Cost window ends at "
                    + str(last_return_date.date())
                    + "; trailing unavailable returns excluded before forming holdings"
                )
    missing_returns = last_return_date is None
    missing_days = 0
    estimated_fees = 0.0
    for day, values in signal.groupby(level="datetime"):
        if last_return_date is not None and day > last_return_date:
            break
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        ranked = (
            finite.droplevel("datetime").sort_index().sort_values(ascending=False, kind="stable")
        )
        selected = ranked.head(strategy.topk)
        weights = {str(name): 1 / len(selected) for name in selected.index} if len(selected) else {}
        keys = weights.keys() | previous.keys()
        buys = sum(max(0, weights.get(k, 0) - previous.get(k, 0)) for k in keys)
        sells = sum(max(0, previous.get(k, 0) - weights.get(k, 0)) for k in keys)
        fee = buys * (costs.buy_commission + costs.slippage) + sells * (
            costs.sell_commission + costs.stamp_duty + costs.slippage
        )
        estimated_fees += fee
        turns.append((buys + sells) / 2)
        if not weights and previous:
            gross.append(0.0)
            net.append(-fee)
        elif weights:
            realized = (
                one_day.xs(day, level="datetime").reindex(list(weights))
                if one_day is not None
                else None
            )
            if realized is None or not np.isfinite(realized).all():
                missing_returns = True
                missing_days += 1
            else:
                value = float(sum(weights[k] * realized.loc[k] for k in weights))
                gross.append(value)
                net.append(value - fee)
        previous = weights
    if missing_returns:
        annual_g = sharpe_g = annual_n = sharpe_n = None
        notes.append(
            f"Cost performance unavailable: missing held returns on {missing_days} days; "
            f"estimated trading fees {estimated_fees:.8g} retained in accounting"
        )
    else:
        annual_g, sharpe_g = _performance(gross)
        annual_n, sharpe_n = _performance(net)
    fields = ["next_open_limit_up", "next_open_limit_down", "next_open_suspended"]
    tradable = None
    limit_ic_loss = None
    if set(fields) <= set(frame.columns):
        states = frame[fields]
        if all(pd.api.types.is_bool_dtype(states[f]) for f in fields):
            known = states.notna().all(axis=1)
            usable = known & ~states.fillna(False).any(axis=1)
            primary_label = labels[config.base.labels.primary_horizon]
            # Primary-horizon IC filtered by entry flags; this does not imply exit fills.
            tradable_daily = daily_corr(signal.where(usable), primary_label, rank=True)
            tradable = mean(tradable_daily)
            raw_daily = primary_ranks
            if not known.all():
                notes.append("Unknown next-open matching flags excluded from tradability metrics")
                raw_daily = daily_corr(signal.where(known), primary_label, rank=True)
            baseline = mean(raw_daily.reindex(tradable_daily.index))
            if tradable is not None and baseline is not None:
                limit_ic_loss = baseline - tradable
            else:
                notes.append("No comparable next-open cross sections for limit IC loss")
        else:
            notes.append("Missing valid next-open boolean matching flags")
    else:
        notes.append("Missing next-open matching flags; tradable IC and limit IC loss unavailable")
    if annual_g is None or annual_n is None:
        notes.append(
            "Cost annualization unavailable: insufficient complete one-day portfolio returns"
        )
    return TurnoverCostMetrics(
        top_n_daily_turnover=float(np.mean(turns)) if turns else 0,
        gross_annual_return=annual_g,
        net_annual_return=annual_n,
        gross_sharpe=sharpe_g,
        net_sharpe=sharpe_n,
        sharpe_erosion=sharpe_g - sharpe_n
        if sharpe_g is not None and sharpe_n is not None
        else None,
        tradable_rank_ic=tradable,
        limit_ic_loss=limit_ic_loss,
    )


def _quantiles(
    signal: pd.Series, label: pd.Series, q: int
) -> tuple[dict[str, float], float | None]:
    finite_labels = label.replace([np.inf, -np.inf], np.nan)
    benchmark = finite_labels.groupby(level="datetime").mean()
    paired = pd.concat(
        [signal.replace([np.inf, -np.inf], np.nan).rename("s"), finite_labels.rename("y")], axis=1
    ).dropna()
    observations = []
    for day, group in paired.groupby(level="datetime"):
        if len(group) < q or group.s.nunique() < q:
            continue
        buckets = pd.qcut(group.s, q, labels=False, duplicates="drop")
        if buckets.nunique() != q:
            continue
        observations.append((group.y - benchmark.loc[day]).groupby(buckets).mean())
    if not observations:
        return {}, None
    returns = pd.concat(observations, axis=1).mean(axis=1).sort_index()
    score = float(
        pd.Series(np.arange(len(returns))).corr(pd.Series(returns.to_numpy()), method="spearman")
    )
    return {f"Q{i + 1}": float(v) for i, v in enumerate(returns)}, (
        score if np.isfinite(score) else None
    )


def _distribution(
    signal: pd.Series,
    label: pd.Series,
    ic: pd.Series,
    ranks: pd.Series,
    notes: list[str],
    split: str,
    evidence: dict[str, bool],
) -> DistributionAsymmetryMetrics:
    q5, mono5 = _quantiles(signal, label, 5)
    q10, mono10 = _quantiles(signal, label, 10)
    evidence[split + "_quantile_5"] = bool(q5)
    if not q5:
        notes.append("Missing " + split + " five-quantile evidence")
    if not q10:
        notes.append(split + " ten-quantile comparison unavailable")
    long, short = q5.get("Q5"), q5.get("Q1")
    share = (
        abs(long) / (abs(long) + abs(short))
        if long is not None and short is not None and abs(long) + abs(short) > 0
        else None
    )
    groups = signal.groupby(level="datetime")
    return DistributionAsymmetryMetrics(
        ic_rank_ic_gap=abs((mean(ic) or 0) - (mean(ranks) or 0)),
        skewness=mean(groups.skew()),
        kurtosis=mean(groups.apply(lambda s: s.kurt())),
        quantile_5_monotonicity=mono5,
        quantile_10_monotonicity=mono10,
        long_excess_return=long,
        short_excess_return=short,
        long_excess_share=share,
        quantile_returns={**q5, **{"10_" + k: v for k, v in q10.items()}},
    )


def split_metrics(
    signal: pd.Series,
    frame: pd.DataFrame,
    labels: Mapping[int, pd.Series],
    config: ExperimentConfig,
    notes: list[str],
    split: str,
    evidence: dict[str, bool],
) -> SplitDiagnosisMetrics:
    primary = config.base.labels.primary_horizon
    ic = daily_corr(signal, labels[primary])
    ranks = daily_corr(signal, labels[primary], rank=True)
    if len(ic) < 2 or len(ranks) < 2:
        raise ValueError("Insufficient " + split + " primary-label IC observations")
    evidence[split + "_primary_icir"] = bool(ranks.std(ddof=1) > 1e-12)
    if not evidence[split + "_primary_icir"]:
        notes.append("Missing " + split + " ICIR variance")
    annual_ic = {str(k): float(v.mean()) for k, v in ic.groupby(ic.index.year)}
    annual_rank = {str(k): float(v.mean()) for k, v in ranks.groupby(ranks.index.year)}
    all_days = frame.index.get_level_values("datetime").unique()
    temporal = TemporalDecayMetrics(
        annual_ic=annual_ic,
        annual_rank_ic=annual_rank,
        rolling_60d_ic_slope=_slope(ic.reindex(all_days), 60),
        rolling_120d_ic_slope=_slope(ic.reindex(all_days), 120),
    )
    horizon_ic = {}
    horizon_ir = {}
    for h, label in labels.items():
        values = daily_corr(signal, label, rank=True)
        if len(values):
            horizon_ic[h] = float(values.mean())
            horizon_ir[h] = icir(values)
        else:
            notes.append(f"{split} horizon {h} unavailable")
    correlations = []
    for _, values in signal.groupby(level="instrument"):
        paired = pd.concat([values, values.shift(1)], axis=1).dropna()
        if len(paired) >= 3 and (paired.std() > 0).all():
            value = float(paired.iloc[:, 0].corr(paired.iloc[:, 1]))
            if np.isfinite(value):
                correlations.append(value)
    rho = float(np.mean(correlations)) if correlations else None
    horizon = HorizonDecayMetrics(
        horizon_rank_ic=horizon_ic,
        horizon_rank_icir=horizon_ir,
        ar1_autocorr=rho,
        half_life_days=-float(np.log(2) / np.log(rho)) if rho is not None and 0 < rho < 1 else None,
    )
    return SplitDiagnosisMetrics(
        ic=float(ic.mean()),
        rank_ic=float(ranks.mean()),
        rank_icir=icir(ranks),
        temporal=temporal,
        horizon=horizon,
        regime=_regime(ranks, market_states(frame)),
        style=_style(signal, frame, labels[primary], ranks, notes, split, evidence),
        turnover_cost=turnover_cost(signal, frame, labels, config, ranks, notes),
        distribution=_distribution(signal, labels[primary], ic, ranks, notes, split, evidence),
    )
