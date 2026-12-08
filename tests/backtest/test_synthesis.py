import numpy as np
import pandas as pd
import pytest

from bookalpha.backtest.synthesis import _shap_importance, fit_synthesis, synthesize_factors
from bookalpha.config import SplitsConfig, load_backtest_config
from bookalpha.schemas import SynthesisMode


@pytest.fixture
def panel():
    dates = pd.bdate_range("2023-01-02", periods=28)
    index = pd.MultiIndex.from_product(
        [dates, [f"S{i:02}" for i in range(20)]], names=["datetime", "instrument"]
    )
    rng = np.random.default_rng(31)
    market = pd.DataFrame(
        {
            "industry": np.tile(["A", "B"], len(index) // 2),
            "market_cap": rng.lognormal(18, 1, len(index)),
        },
        index=index,
    )
    factors = {name: pd.Series(rng.normal(size=len(index)), index=index) for name in ("x", "y")}
    labels = factors["x"] - 0.2 * factors["y"] + rng.normal(size=len(index))
    labels.attrs["horizon"] = 1
    config = load_backtest_config("configs/backtest.yaml")
    config.synthesis.rolling_icir_window = 7
    config.synthesis.rolling_icir_lag = 2
    config.synthesis.lgbm_params.update(num_boost_round=12, early_stopping_rounds=3, num_threads=1)
    splits = SplitsConfig.model_validate(
        {
            key: {"start_date": dates[start].date(), "end_date": dates[end].date()}
            for key, start, end in (("train", 0, 13), ("valid", 14, 21), ("test", 22, 27))
        }
    )
    return dates, market, factors, labels, config, splits


def test_equal_weight_neutrality(panel):
    days, market, factors, labels, config, splits = panel
    index = market.loc[: days[21]].index
    market = market.loc[index].copy()
    labels.attrs["splits"] = splits.model_dump(mode="json")
    market.iloc[0, 0] = None
    scores = []
    for name, factor in factors.items():
        scores.append(
            synthesize_factors(
                {name: factor.loc[index]},
                labels.loc[index],
                mode=SynthesisMode.EQUAL_WEIGHT,
                config=config,
                market=market,
                splits=splits,
            )
        )
    combined = synthesize_factors(
        {k: v.loc[index] for k, v in factors.items()},
        labels.loc[index],
        mode=SynthesisMode.EQUAL_WEIGHT,
        config=config,
        market=market,
    )
    assert pd.isna(combined.iloc[0])
    np.testing.assert_allclose(combined, (scores[0] + scores[1]) / 2, equal_nan=True)
    groups = [index.get_level_values("datetime"), market.industry]
    np.testing.assert_allclose(combined.groupby(groups).mean(), 0, atol=1e-12)
    np.testing.assert_allclose(
        (combined * np.log(market.market_cap)).groupby(level=0).mean(), 0, atol=1e-12
    )
    np.testing.assert_allclose(scores[0].groupby(level=0).std(ddof=0), 1)


def test_rolling_uses_only_mature_primary_labels(panel):
    days, market, factors, labels, config, splits = panel
    dates = labels.index.get_level_values("datetime")
    fit_rows = dates <= days[21]
    primary = {k: v[fit_rows] for k, v in factors.items()}
    kwargs = dict(
        mode=SynthesisMode.ROLLING_ICIR, config=config, splits=splits, market=market[fit_rows]
    )
    fitted = fit_synthesis(primary, labels[fit_rows], **kwargs)
    changed = labels.copy()
    changed.loc[days[10]] *= -1
    alternative = fit_synthesis(primary, changed[fit_rows], **kwargs)
    pd.testing.assert_frame_equal(
        fitted.weights.loc[: days[11]], alternative.weights.loc[: days[11]]
    )
    assert not np.allclose(fitted.weights.loc[days[12]], alternative.weights.loc[days[12]])
    # The oldest date in the inclusive window drops out at t = change_date + window + 1.
    pd.testing.assert_frame_equal(
        fitted.weights.loc[days[18] :], alternative.weights.loc[days[18] :]
    )
    with pytest.raises(ValueError, match="Test"):
        fit_synthesis(factors, labels, **{**kwargs, "market": market})
    target = {k: v[~fit_rows] for k, v in factors.items()}
    with pytest.raises(ValueError):
        fitted.predict(target, market=market[~fit_rows])


def test_rolling_test_weights_follow_inclusive_primary_window():
    days = pd.bdate_range("2021-01-04", periods=280)
    first_test, changed_day = 134, 142
    splits = SplitsConfig.model_validate(
        {
            split: {"start_date": days[start].date(), "end_date": days[end].date()}
            for split, start, end in (
                ("train", 0, 59),
                ("valid", 60, 129),
                ("test", first_test, 279),
            )
        }
    )
    cfg = load_backtest_config("configs/backtest.yaml")
    index = pd.MultiIndex.from_product([days, range(5)], names=["datetime", "instrument"])
    # Constant exposures preserve these two cross-sectional rankings after neutralization.
    market = pd.DataFrame({"industry": "A", "market_cap": 100.0}, index=index)
    ranks = np.array([[-2, -1, 0, 1, 2], [2, -2, 1, -1, 0]])
    features = {
        name: pd.Series(np.tile(row, len(days)), index=index)
        for name, row in zip(("x", "y"), ranks, strict=True)
    }
    rng = np.random.default_rng(31)
    outcomes = rng.normal(size=(len(days), 5)) + ranks[0] * 0.5
    outcomes[changed_day] = ranks[0]
    # Match the production 5-day label mask before each segment boundary.
    for end in (60, 130, len(days)):
        outcomes[end - 6 : end] = np.nan
    # Sessions between Valid and Test age the rolling history without providing labels.
    outcomes[130:first_test] = np.nan
    labels = pd.Series(outcomes.ravel(), index=index)
    labels.attrs.update(horizon=5, exchange_calendar=tuple(days))
    historical = index.get_level_values("datetime") <= days[129]
    heldout = index.get_level_values("datetime") >= days[first_test]
    fitted = fit_synthesis(
        {name: value[historical] for name, value in features.items()},
        labels[historical],
        market=market[historical],
        config=cfg,
        splits=splits,
        mode=SynthesisMode.ROLLING_ICIR,
    )
    target = {name: value[heldout] for name, value in features.items()}
    test_market = market[heldout]
    rolling = fitted.with_test_weights(target, labels[heldout], market=test_market)
    ranking = pd.DataFrame(outcomes).rank(axis=1).to_numpy()
    day_ics = pd.DataFrame(
        [[np.corrcoef(row, feature)[0, 1] for feature in ranks] for row in ranking]
    )
    for t in (first_test, changed_day + 6, changed_day + 120, len(days) - 1):
        window = day_ics.iloc[t - 120 : t - 6 + 1]
        icir = window.mean() / window.std()
        np.testing.assert_allclose(rolling.weights.loc[days[t]], icir / icir.abs().sum())

    changed = labels[heldout].copy()
    changed.loc[days[changed_day]] *= -1
    other = fitted.with_test_weights(target, changed, market=test_market)
    signal = rolling.predict(target, market=test_market)
    alternative = other.predict(target, market=test_market)
    for t in (changed_day + 6, changed_day + 120):
        assert not np.allclose(signal.loc[days[t]], alternative.loc[days[t]])
    np.testing.assert_allclose(
        signal.loc[: days[changed_day + 5]], alternative.loc[: days[changed_day + 5]]
    )
    np.testing.assert_allclose(
        signal.loc[days[changed_day + 121] :], alternative.loc[days[changed_day + 121] :]
    )


@pytest.mark.parametrize(
    "mode",
    [
        SynthesisMode.LIGHTGBM,
        SynthesisMode.ALPHA158_INCREMENTAL,
        SynthesisMode.ALPHA158_BASELINE,
    ],
)
def test_real_qlib_tree_on_held_out_rows(panel, tmp_path, monkeypatch, mode):
    pytest.importorskip("qlib")
    pytest.importorskip("lightgbm")
    monkeypatch.chdir(tmp_path)
    days, _, factors, labels, config, splits = panel
    auto = {} if mode == SynthesisMode.ALPHA158_BASELINE else factors
    rng = np.random.default_rng(123)
    alpha = pd.DataFrame(
        rng.normal(size=(len(labels), 158)),
        index=labels.index,
        columns=[f"A{i}" for i in range(158)],
    )
    fit_rows = labels.index.get_level_values(0) <= days[21]
    fitted = fit_synthesis(
        {k: v[fit_rows] for k, v in auto.items()},
        labels[fit_rows],
        mode=mode,
        config=config,
        splits=splits,
        alpha158=alpha[fit_rows],
    )
    predicted = fitted.predict(
        {k: v[~fit_rows] for k, v in auto.items()}, alpha158=alpha[~fit_rows]
    )
    assert predicted.index.equals(labels[~fit_rows].index)
    assert np.isfinite(predicted).all() and predicted.nunique() > 1
    assert predicted.attrs["factor_ids"] == list(auto)
    assert set(predicted.attrs["feature_importance"]) == set(fitted.columns)
    assert 0 <= fitted.metadata["auto_gain_share"] <= 1
    assert set(fitted.metadata["auto_gain_ranks"]) == set(auto)
    assert set(fitted.metadata["mean_abs_shap"]) == set(fitted.columns)
    assert set(fitted.metadata["auto_shap_ranks"]) == set(auto)
    assert 0 <= fitted.metadata["auto_shap_share"] <= 1
    sample = fitted.metadata["shap_sample"]
    assert sample["split"] == "valid"
    assert sample["start_date"] == str(splits.valid.start_date)
    assert sample["end_date"] == str(splits.valid.end_date)
    assert sample["population_rows"] == sample["sample_rows"] == 160
    with pytest.raises(ValueError, match="Test"):
        fit_synthesis(auto, labels, mode=mode, config=config, splits=splits, alpha158=alpha)


def test_shap_is_bounded_deterministic_and_excludes_expected_value(monkeypatch):
    monkeypatch.setattr("bookalpha.backtest.synthesis._SHAP_SAMPLE_LIMIT", 4)
    frame = pd.DataFrame({"alpha": np.arange(30), "auto": np.arange(30)})
    valid = (frame.alpha >= 10) & (frame.alpha < 20) & (frame.alpha % 2 == 0)

    class Booster:
        def predict(self, features, *, pred_contrib):
            assert pred_contrib
            self.sample = features
            # Mixed signs must not cancel; the last, huge column is the intercept.
            return np.array([[-3, 12, 1000], [3, -12, 1000], [-3, 12, 1000], [3, -12, 1000]])

    model = Booster()
    args = (model, frame, valid.to_numpy(), ("2021-01-01", "2021-12-31"), ("auto",), 42)
    first = _shap_importance(*args)
    sampled = model.sample.copy()
    assert len(sampled) == 4 and set(sampled[:, 0]).issubset(frame.alpha[valid])
    assert _shap_importance(*args) == first
    np.testing.assert_array_equal(model.sample, sampled)
    assert first["shap_sample"]["sample_rows"] == 4
    assert first["shap_sample"]["population_rows"] == 5
    assert first["mean_abs_shap"] == {"alpha": 3.0, "auto": 12.0}
    assert first["auto_shap_ranks"] == {"auto": 1}
    assert first["auto_shap_share"] == pytest.approx(0.8)
