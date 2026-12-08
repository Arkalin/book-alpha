import numpy as np
import pandas as pd
import pytest

from bookalpha.backtest.synthesis import fit_synthesis, synthesize_factors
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
    signal = fitted.predict(target, market=market[~fit_rows])
    # Score each factor in the new cross sections and use the last primary weights.
    expected = pd.Series(0.0, index=signal.index)
    for k in factors:
        one = fit_synthesis(
            {k: primary[k]},
            labels[fit_rows],
            mode=SynthesisMode.EQUAL_WEIGHT,
            config=config,
            splits=splits,
        )
        expected += (
            one.predict({k: target[k]}, market=market[~fit_rows]) * fitted.weights[k].iloc[-1]
        )
    np.testing.assert_allclose(signal, expected)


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
    with pytest.raises(ValueError, match="Test"):
        fit_synthesis(auto, labels, mode=mode, config=config, splits=splits, alpha158=alpha)
