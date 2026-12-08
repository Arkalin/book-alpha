"""Fit factor combinations on the primary universe and apply them without refitting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bookalpha.config import BacktestConfig, SplitsConfig
from bookalpha.schemas import SynthesisMode

_LINEAR = {SynthesisMode.EQUAL_WEIGHT, SynthesisMode.ROLLING_ICIR}
_WITH_ALPHA = {SynthesisMode.ALPHA158_BASELINE, SynthesisMode.ALPHA158_INCREMENTAL}
ICIR_PROTOCOL = "daily_matured_primary_rank_icir"
_SHAP_SAMPLE_LIMIT = 2_048


def _check_index(index: pd.Index) -> None:
    if (
        not isinstance(index, pd.MultiIndex)
        or list(index.names) != ["datetime", "instrument"]
        or not isinstance(index.get_level_values("datetime"), pd.DatetimeIndex)
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("Expected a unique, sorted (datetime, instrument) market panel")


def _feature_frame(
    factors: Mapping[str, pd.Series], alpha158: pd.DataFrame | None, mode: SynthesisMode
) -> pd.DataFrame:
    if mode == SynthesisMode.ALPHA158_BASELINE and factors:
        raise ValueError("Alpha158 baseline takes an empty AutoFactors mapping")
    if mode != SynthesisMode.ALPHA158_BASELINE and not factors:
        raise ValueError(f"{mode.value} requires at least one factor")
    if mode in _WITH_ALPHA:
        if alpha158 is None or len(alpha158.columns) != 158 or not alpha158.columns.is_unique:
            raise ValueError("Expected 158 distinct Alpha158 columns")
        if set(alpha158.columns).intersection(factors):
            raise ValueError("Factor IDs overlap with Alpha158 column names")
        index = alpha158.index
    else:
        index = next(iter(factors.values())).index
    _check_index(index)
    if not all(series.index.equals(index) for series in factors.values()):
        raise ValueError("Misaligned factor and feature panels")
    frame = pd.DataFrame(factors, index=index)
    if mode in _WITH_ALPHA:
        frame = pd.concat([alpha158, frame], axis=1)
    if not all(isinstance(c, str) and c for c in frame):
        raise ValueError("Features require nonempty string names")
    return frame.replace([np.inf, -np.inf], np.nan)


def _neutralize(features: pd.DataFrame, market: pd.DataFrame | None, mad_n: float) -> pd.DataFrame:
    """Daily MAD clipping, industry fixed effects + log cap regression, population Z-score."""
    if market is None or not {"market_cap", "industry"}.issubset(market):
        raise ValueError("Linear synthesis requires market with industry and market_cap")
    if not market.index.equals(features.index):
        raise ValueError("Misaligned market exposures")
    if mad_n <= 0:
        raise ValueError("winsorize_mad_n must be positive")
    dates = features.index.get_level_values("datetime")
    industry = market["industry"]
    cap = market["market_cap"]
    log_cap = np.log(cap.where((cap > 0) & np.isfinite(cap)))
    exposures_valid = log_cap.notna() & industry.notna()
    result = {}
    for name, raw in features.items():
        value = raw.where(exposures_valid)
        median = value.groupby(dates).transform("median")
        mad = (value - median).abs().groupby(dates).transform("median")
        value = value.clip(median - mad_n * mad, median + mad_n * mad)
        # Within-industry demeaning is exactly OLS with industry dummies.
        design = log_cap.where(value.notna())
        groups = [dates, industry]
        x = design - design.groupby(groups, observed=True).transform("mean")
        y = value - value.groupby(groups, observed=True).transform("mean")
        xx = x.pow(2).groupby(dates).transform("sum")
        xy = x.mul(y).groupby(dates).transform("sum")
        residual = y - x * xy.div(xx.where(xx > 0)).fillna(0)
        residual -= residual.groupby(dates).transform("mean")
        std = residual.groupby(dates).transform("std", ddof=0)
        tolerance = 32 * np.finfo(float).eps * value.abs().groupby(dates).transform("max")
        # Zero dispersion means a neutral score; keep missing exposures/factors missing.
        result[name] = residual.div(std.where(std > tolerance)).fillna(0).where(value.notna())
    return pd.DataFrame(result, index=features.index)


def _daily_rank_ic(
    features: pd.DataFrame,
    labels: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if not labels.index.equals(features.index):
        raise ValueError("Misaligned labels and factors")
    dates = features.index.get_level_values("datetime")
    calendar = pd.DatetimeIndex(
        labels.attrs.get("exchange_calendar", labels.attrs.get("trading_calendar", dates.unique()))
    )
    calendar = calendar[calendar >= start]
    if end is not None:
        calendar = calendar[calendar <= end]
    if (
        not calendar.is_unique
        or not calendar.is_monotonic_increasing
        or not dates.isin(calendar).all()
    ):
        raise ValueError("Invalid trading calendar for rolling ICIR")
    daily = {}
    for name, values in features.items():
        pair = pd.concat([values, labels], axis=1).dropna()
        ranks = pair.groupby(level="datetime").rank()
        centered = ranks - ranks.groupby(level="datetime").transform("mean")
        x, y = centered.iloc[:, 0], centered.iloc[:, 1]
        xy = (x * y).groupby(level="datetime").sum()
        norm = np.sqrt(x.pow(2).groupby(level=0).sum() * y.pow(2).groupby(level=0).sum())
        daily[name] = xy / norm.where(norm > 0)
    return pd.DataFrame(daily, index=calendar)


def _rolling_weights(ic: pd.DataFrame, window: int, lag: int, horizon: int) -> pd.DataFrame:
    if not 1 <= lag < window or lag < horizon + 1:
        raise ValueError("ICIR window must exceed a positive lag covering label maturity")
    # At close t the newest eligible label is t-lag. Both endpoints are inclusive.
    history = ic.shift(lag).rolling(window - lag + 1, min_periods=2)
    ratios = history.mean() / history.std().clip(lower=1e-8)
    weights = ratios.fillna(0)
    gross = weights.abs().sum(axis=1)
    return weights.div(gross.where(gross > 0), axis=0).fillna(1 / len(ic.columns))


def _fit_tree(
    features: pd.DataFrame,
    labels: pd.Series,
    segments: dict[str, tuple[str, str]],
    config: BacktestConfig,
    seed: int,
) -> Any:
    """Fit Qlib's LGBModel using its native DatasetH and a local MLflow recorder."""
    qlib = import_module("qlib")
    if not import_module("qlib.config").C.registered:
        qlib.init()
    handler = import_module("qlib.data.dataset.handler").DataHandlerLP
    dataset = import_module("qlib.data.dataset").DatasetH
    model_cls = import_module("qlib.contrib.model.gbdt").LGBModel
    recorder = import_module("qlib.workflow").R
    keep = labels.notna() & features.notna().any(axis=1)
    data = pd.concat({"feature": features, "label": labels.to_frame("return")}, axis=1)
    training = dataset(handler.from_df(data.loc[keep].astype("float32")), segments)
    params = {"seed": seed, "num_threads": 4, **config.synthesis.lgbm_params}
    model = model_cls(**params)
    # A SQL tracking store works with both MLflow 2 and 3. Keep it beside Qlib's
    # default ignored experiment artifacts and preserve the active data provider.
    tracking = Path("mlruns").resolve()
    tracking.mkdir(exist_ok=True)
    with recorder.start(
        experiment_name="BookAlpha", uri=f"sqlite:///{tracking.as_posix()}/runs.db"
    ):
        model.fit(training, verbose_eval=0)
    return model.model


def _shap_importance(
    booster: Any,
    features: pd.DataFrame,
    valid_usable: np.ndarray,
    bounds: tuple[str, str],
    factor_ids: tuple[str, ...],
    seed: int,
) -> dict[str, Any]:
    positions = np.flatnonzero(valid_usable)
    population = len(positions)
    if population > _SHAP_SAMPLE_LIMIT:
        positions = np.sort(
            np.random.default_rng(seed).choice(positions, _SHAP_SAMPLE_LIMIT, replace=False)
        )
    sample = {
        "split": "valid",
        "start_date": bounds[0],
        "end_date": bounds[1],
        "population_rows": population,
        "sample_rows": len(positions),
        "policy": "finite-label rows with any observed feature; uniform without replacement",
        "seed": seed,
    }
    try:
        contributions = np.asarray(
            booster.predict(features.iloc[positions].to_numpy(), pred_contrib=True), dtype=float
        )
    except import_module("lightgbm.basic").LightGBMError:
        return {"shap_sample": sample, "shap_unavailable": "Booster does not support contributions"}
    if (
        contributions.shape != (len(positions), len(features.columns) + 1)
        or not np.isfinite(contributions).all()
    ):
        return {"shap_sample": sample, "shap_unavailable": "Expected finite scalar TreeSHAP values"}
    # LightGBM appends the base margin; it is not a feature contribution.
    magnitudes = np.abs(contributions[:, :-1]).mean(axis=0)
    importance = dict(zip(features.columns, map(float, magnitudes), strict=True))
    ranked = sorted(importance, key=importance.__getitem__, reverse=True)
    total = sum(importance.values())
    return {
        "shap_sample": sample,
        "mean_abs_shap": importance,
        "auto_shap_ranks": {name: ranked.index(name) + 1 for name in factor_ids},
        "auto_shap_share": sum(importance[name] for name in factor_ids) / total if total else None,
    }


@dataclass
class FittedSynthesis:
    mode: SynthesisMode
    factor_ids: tuple[str, ...]
    columns: tuple[str, ...]
    mad_n: float
    weights: pd.DataFrame | None = None
    booster: Any = None
    feature_importance: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    daily_ic: pd.DataFrame | None = field(default=None, repr=False)

    def with_test_weights(
        self, factors: Mapping[str, pd.Series], labels: pd.Series, *, market: pd.DataFrame
    ) -> FittedSynthesis:
        """Extend the primary pool's IC history for walk-forward scoring of every universe."""
        if self.mode != SynthesisMode.ROLLING_ICIR or self.daily_ic is None:
            raise ValueError("Only rolling ICIR has a primary-universe IC history")
        features = _feature_frame(factors, None, self.mode)
        if set(features.columns) != set(self.columns):
            raise ValueError("Test factor names differ from the fitted model")
        scores = _neutralize(features.loc[:, list(self.columns)], market, self.mad_n)
        start = self.daily_ic.index[-1] + pd.Timedelta(days=1)
        test_ic = _daily_rank_ic(scores, labels.replace([np.inf, -np.inf], np.nan), start)
        ic = pd.concat([self.daily_ic, test_ic])
        weights = _rolling_weights(
            ic,
            self.metadata["icir_window"],
            self.metadata["icir_lag"],
            labels.attrs.get("horizon", 0),
        )
        return replace(self, weights=weights, daily_ic=ic)

    def predict(
        self,
        factors: Mapping[str, pd.Series],
        *,
        market: pd.DataFrame | None = None,
        alpha158: pd.DataFrame | None = None,
    ) -> pd.Series:
        """Score any universe using the original feature names and frozen parameters."""
        features = _feature_frame(factors, alpha158, self.mode)
        if set(features.columns) != set(self.columns):
            raise ValueError("Prediction feature names differ from the fitted model")
        features = features.loc[:, list(self.columns)]
        if self.mode in _LINEAR:
            scores = _neutralize(features, market, self.mad_n)
            if self.weights is None:
                signal = scores.mean(axis=1)
            else:
                dates = scores.index.get_level_values("datetime")
                if not dates.isin(self.weights.index).all():
                    raise ValueError("Missing daily primary ICIR weights for prediction dates")
                weights = self.weights.reindex(dates)
                weights.index = scores.index
                exposure = weights.abs().where(scores.notna()).sum(axis=1)
                signal = (scores * weights).sum(axis=1) / exposure.where(exposure > 0)
        else:
            signal = pd.Series(self.booster.predict(features.to_numpy()), index=features.index)
            signal = signal.where(features.notna().any(axis=1))
        signal = signal.rename(self.mode.value)
        signal.attrs.update(
            factor_ids=list(self.factor_ids),
            feature_importance=self.feature_importance.copy(),
            metadata=self.metadata.copy(),
        )
        return signal


def fit_synthesis(
    factors: Mapping[str, pd.Series],
    labels: pd.Series,
    *,
    mode: SynthesisMode,
    config: BacktestConfig,
    splits: SplitsConfig,
    market: pd.DataFrame | None = None,
    alpha158: pd.DataFrame | None = None,
    random_seed: int = 42,
) -> FittedSynthesis:
    """Fit on primary-universe Train/Valid data, with no held-out rows allowed."""
    mode = SynthesisMode(mode)
    features = _feature_frame(factors, alpha158, mode)
    if not labels.index.equals(features.index):
        raise ValueError("Misaligned labels and factors")
    dates = labels.index.get_level_values("datetime")
    segments = {
        key: (bounds.start_date.isoformat(), bounds.end_date.isoformat())
        for key, bounds in (("train", splits.train), ("valid", splits.valid))
    }
    train = (dates >= segments["train"][0]) & (dates <= segments["train"][1])
    valid = (dates >= segments["valid"][0]) & (dates <= segments["valid"][1])
    if labels.empty or not (train | valid).all():
        raise ValueError("Fitting requires Train/Valid data only; Test is held out")
    fitted = FittedSynthesis(
        mode, tuple(factors), tuple(features.columns), config.synthesis.winsorize_mad_n
    )
    labels = labels.replace([np.inf, -np.inf], np.nan)
    if mode in _LINEAR:
        if mode == SynthesisMode.ROLLING_ICIR:
            scores = _neutralize(features, market, fitted.mad_n)
            ic = _daily_rank_ic(
                scores,
                labels,
                pd.Timestamp(splits.train.start_date),
                pd.Timestamp(splits.valid.end_date),
            )
            window = config.synthesis.rolling_icir_window
            lag = config.synthesis.rolling_icir_lag
            fitted.daily_ic = ic
            fitted.weights = _rolling_weights(ic, window, lag, labels.attrs.get("horizon", 0))
            fitted.metadata.update(
                icir_weight_protocol=ICIR_PROTOCOL,
                icir_window=window,
                icir_lag=lag,
                icir_cold_start="Equal weights until two usable historical ICs",
            )
        return fitted

    usable = labels.notna() & features.notna().any(axis=1)
    if min(int((usable & train).sum()), int((usable & valid).sum())) < 2:
        raise ValueError("Tree synthesis requires labeled Train and Valid observations")
    fitted.booster = _fit_tree(features, labels, segments, config, random_seed)
    gains = fitted.booster.feature_importance(importance_type="gain")
    fitted.feature_importance = dict(zip(fitted.columns, map(float, gains), strict=True))
    ranked = sorted(fitted.columns, key=fitted.feature_importance.__getitem__, reverse=True)
    auto_gain = sum(fitted.feature_importance[name] for name in factors)
    total_gain = sum(fitted.feature_importance.values())
    fitted.metadata.update(
        best_iteration=int(fitted.booster.best_iteration),
        auto_gain_ranks={name: ranked.index(name) + 1 for name in factors},
        auto_gain_share=auto_gain / total_gain if total_gain > 0 else None,
    )
    fitted.metadata.update(
        _shap_importance(
            fitted.booster,
            features,
            (usable & valid).to_numpy(),
            segments["valid"],
            fitted.factor_ids,
            random_seed,
        )
    )
    return fitted


def synthesize_factors(
    factors: Mapping[str, pd.Series],
    labels: pd.Series,
    *,
    mode: SynthesisMode,
    config: BacktestConfig,
    alpha158: pd.DataFrame | None = None,
    market: pd.DataFrame | None = None,
    splits: SplitsConfig | None = None,
    random_seed: int = 42,
) -> pd.Series:
    """Fit and score one Train/Valid universe using loader metadata or explicit splits."""
    if splits is None:
        if "splits" not in labels.attrs:
            raise ValueError("Pass splits=config.base.splits to isolate the fitting periods")
        splits = SplitsConfig.model_validate(labels.attrs["splits"])
    fitted = fit_synthesis(
        factors,
        labels,
        mode=mode,
        config=config,
        splits=splits,
        market=market,
        alpha158=alpha158,
        random_seed=random_seed,
    )
    return fitted.predict(factors, market=market, alpha158=alpha158)
