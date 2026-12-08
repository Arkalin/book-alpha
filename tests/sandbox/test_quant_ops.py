"""Hand-computed examples and invariants for the complete operator interface."""

import numpy as np
import pandas as pd
import pytest

from bookalpha.sandbox import quant_ops as q


def panel(a, b=None):
    b = b if b is not None else [10 * x for x in a]
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-01", periods=len(a)), ["A", "B"]],
        names=["datetime", "instrument"],
    )
    return pd.Series(np.column_stack([a, b]).ravel(), index=idx, dtype=float)


def test_validation():
    s = panel([1, 2, 3])
    for w in (-1, 0, True, 1.5):
        with pytest.raises(ValueError):
            q.ts_mean(s, w)
    for d in (-1, True, 1.5):
        with pytest.raises(ValueError):
            q.ts_delay(s, d)
    for wrong in (s.iloc[::-1], pd.concat([s, s]), s.reset_index(drop=True)):
        with pytest.raises(ValueError):
            q.cs_rank(wrong)
    with pytest.raises(ValueError, match="Misaligned"):
        q.ts_corr(s, s.iloc[1:], 2)
    assert q.ts_mean(panel([1, np.inf, 3]), 2).isna().all()


def test_trailing_and_ties():
    s = panel([1, 2, 2, 4])
    assert q.ts_mean(s, 3).xs("A", level="instrument").iloc[-1] == pytest.approx(8 / 3)
    assert q.ts_std(s, 3).xs("A", level="instrument").iloc[-1] == pytest.approx(np.sqrt(4 / 3))
    assert q.ts_rank(s, 3).xs("A", level="instrument").iloc[2] == pytest.approx(2.5 / 3)
    assert q.ts_delay(s, 0).equals(s)
    assert (q.ts_delta(s, 0) == 0).all()
    assert q.ts_delay(s, 1).iloc[:2].isna().all()
    assert q.ts_mean(s, 3).iloc[:4].isna().all()
    assert q.ts_mean(s, 2).index.equals(s.index)
    assert q.ts_zscore(panel([2, 2, 2]), 2).isna().all()


def test_pairs():
    s = panel([1, 2, 4, 8])
    y = 2 * s + 3
    valid = q.ts_beta(y, s, 3).dropna()
    assert np.allclose(valid, 2)
    assert np.allclose(q.ts_ols_resid(y, s, 3).dropna(), 0, atol=1e-12)
    assert np.allclose(q.ts_corr(s, y, 3).dropna(), 1)
    assert q.ts_cov(s, y, 3).xs("A", level="instrument").iloc[2] == pytest.approx(14 / 3)
    assert q.ts_beta(s, s * 0 + 1, 2).isna().all()


def test_shape_and_extrema():
    s = panel([1, 2, 3, 4])
    assert q.ts_skew(s, 4).iloc[-1] == pytest.approx(0)
    assert q.ts_kurt(s, 4).iloc[-1] == pytest.approx(-1.2)
    assert q.ts_skew(s, 2).isna().all()
    assert q.ts_kurt(s, 3).isna().all()
    assert q.ts_kurt(s * 0 + 2, 4).isna().all()
    tied = panel([5, 2, 5])
    assert q.ts_argmax(tied, 3).iloc[-1] == 2
    assert q.ts_min(tied, 3).iloc[-1] == 20
    assert q.ts_max(tied, 3).iloc[-1] == 50


def test_weighting_and_frac():
    s = panel([1, 2, 3, 4])
    assert q.ts_decay_linear(s, 3).xs("A", level="instrument").iloc[2] == pytest.approx(14 / 6)
    assert q.ts_ema(s, 3).xs("A", level="instrument").iloc[2] == pytest.approx(2.25)
    gaps = panel([1, 2, np.nan, 3, 4, 5])
    assert q.ts_ema(gaps, 2).xs("A", level="instrument").iloc[3:4].isna().all()
    assert q.ts_ema(gaps, 2).xs("A", level="instrument").iloc[4] == pytest.approx(11 / 3)
    assert q.frac_diff(s, 0, 3).equals(s)
    assert q.frac_diff(s, 1, 2).xs("A", level="instrument").iloc[-1] == 1
    assert q.frac_diff(s, 0.5, 3).xs("A", level="instrument").iloc[2] == pytest.approx(1.875)
    for d in (-1, np.nan, True):
        with pytest.raises(ValueError):
            q.frac_diff(s, d, 2)


def test_cross_sections():
    s = panel([1, 2], [3, 6])
    assert q.cs_rank(s).tolist() == [0.5, 1, 0.5, 1]
    assert q.cs_demean(s).tolist() == [-1, 1, -2, 2]
    assert q.cs_zscore(s).tolist() == [-1, 1, -1, 1]
    assert q.cs_zscore(s * 0 + 1).isna().all()
    singleton = s.iloc[::2]
    assert (q.cs_rank(singleton) == 1).all()
    assert q.cs_zscore(singleton).isna().all()
    industry = pd.Series(["X", "Y"] * 2, index=s.index)
    assert (q.cs_group_demean(s, industry) == 0).all()
    assert (q.cs_group_rank(s, industry) == 1).all()
    assert q.cs_winsorize_mad(s, 0.1).max() < s.max()
    assert q.cs_winsorize_mad(s * 0 + 1).equals(s * 0 + 1)


def test_cross_sectional_medians_broadcast_only_finite_peers():
    dates = pd.date_range("2020-01-01", periods=3)
    index = pd.MultiIndex.from_product([dates, list("ABCDEF")], names=["datetime", "instrument"])
    values = pd.Series(
        [1, 9, np.nan, 4, 101, np.inf, 2, -np.inf, 4, np.nan, 100, 0] + [np.nan] * 6,
        dtype="Float32",
        index=index,
        name="signal",
    )
    group = pd.Series(pd.Categorical(["X", "X", "X", "Y", None, "Z"] * 3), index=index)
    expected = pd.Series([6.5] * 6 + [3.0] * 6 + [np.nan] * 6, index=index, name=values.name)
    expected_group = pd.Series(
        [5, 5, 5, 4, np.nan, np.nan, 3, 3, 3, np.nan, np.nan, 0] + [np.nan] * 6,
        dtype=float,
        index=index,
        name=values.name,
    )
    pd.testing.assert_series_equal(q.cs_median(values), expected, check_exact=True)
    pd.testing.assert_series_equal(
        q.cs_group_median(values, group), expected_group, check_exact=True
    )
    pd.testing.assert_series_equal(q.cs_median(values.iloc[:0]), expected.iloc[:0])
    pd.testing.assert_series_equal(
        q.cs_group_median(values.iloc[:0], group.iloc[:0]), expected_group.iloc[:0]
    )
    with pytest.raises(ValueError, match="Misaligned"):
        q.cs_group_median(values, group.iloc[1:])
    with pytest.raises(ValueError, match="real numeric"):
        q.cs_median(group)


def test_cross_sectional_medians_do_not_overflow_on_finite_peers():
    large = np.finfo(float).max
    small = np.finfo(float).smallest_subnormal
    values = panel([large, -large, small], [large, -large, small])
    group = pd.Series("X", index=values.index)
    pd.testing.assert_series_equal(q.cs_median(values), values, check_exact=True)
    pd.testing.assert_series_equal(q.cs_group_median(values, group), values, check_exact=True)


def test_weights_and_regression():
    s = panel([1, 2], [3, 6])
    w = pd.Series([1.0, 3.0] * 2, index=s.index)
    assert q.cs_weighted_mean(s, w).tolist() == [2.5, 2.5, 5, 5]
    industry = pd.Series("I", index=s.index)
    assert q.cs_group_weighted_mean(s, industry, w).equals(q.cs_weighted_mean(s, w))
    assert q.cs_weighted_mean(s, w * 0).isna().all()
    with pytest.raises(ValueError, match="Negative"):
        q.cs_weighted_mean(s, -w)
    w.iloc[0] = np.nan
    assert np.isnan(q.cs_weighted_mean(s, w).iloc[0])
    assert q.cs_weighted_mean(s, w).iloc[1] == 3
    assert np.allclose(q.cs_resid(3 * s + 2, s), 0)
    assert np.allclose(q.cs_neutralize(3 * s + 2, industry, s, [s, s]), 0)
    missing = s.copy()
    missing.iloc[0] = np.nan
    assert np.isnan(q.cs_neutralize(s, industry, missing).iloc[0])
    with pytest.raises(ValueError, match="Misaligned"):
        q.cs_neutralize(s, industry, s, pd.DataFrame({"bad": s.iloc[1:]}))


@pytest.mark.parametrize("name", q.TS_OPERATORS)
def test_every_temporal_operator_is_prefix_invariant(name):
    s = panel([1, 3, 2, 6, 4, 9, 5, 8])
    fn = getattr(q, name)

    def call(values):
        if name in ("ts_corr", "ts_cov", "ts_beta", "ts_ols_resid"):
            return fn(values, values * 2 + 1, 3)
        if name == "frac_diff":
            return fn(values, 0.4, 3)
        if name == "ts_trading_day_index":
            return fn(values)
        return fn(values, 2 if name in ("ts_delay", "ts_delta") else 3)

    original = call(s)
    prefix = s.iloc[:10]
    assert np.allclose(call(prefix), original.loc[prefix.index], equal_nan=True)
    changed = s.copy()
    changed.iloc[10:] *= 100
    assert np.allclose(call(changed).loc[prefix.index], original.loc[prefix.index], equal_nan=True)


def test_trading_day_index_uses_only_observed_dates_and_is_exactly_prefix_invariant():
    dates = pd.to_datetime(["2020-01-03", "2020-01-06", "2020-01-07", "2020-01-09"])
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["datetime", "instrument"])
    values = pd.Series(range(len(index)), index=index, name="signal").drop(
        [(dates[1], "A"), (dates[2], "A"), (dates[2], "B")]
    )
    expected = pd.Series([0.0, 0.0, 1.0, 2.0, 2.0], index=values.index, name=values.name)
    ordinals = q.ts_trading_day_index(values)
    pd.testing.assert_series_equal(ordinals, expected, check_exact=True)
    assert (q.ts_delta(ordinals, 1) == 1).tolist() == [False, False, True, False, True]
    pd.testing.assert_series_equal(q.ts_trading_day_index(values.iloc[:0]), expected.iloc[:0])
    flags = pd.Series([True, pd.NA, False, True, False], index=values.index, dtype="boolean")
    observed_days = values.index.get_level_values("datetime")
    for cut in observed_days.unique()[:-1]:
        past = observed_days <= cut
        pd.testing.assert_series_equal(
            q.ts_trading_day_index(values.loc[past]), expected.loc[past], check_exact=True
        )
        changed = values.where(past, -100)
        pd.testing.assert_series_equal(
            q.ts_trading_day_index(changed).loc[past], expected.loc[past], check_exact=True
        )
        changed_flags = flags.where(past, ~flags)
        pd.testing.assert_series_equal(
            q.ts_trading_day_index(changed_flags).loc[past],
            expected.loc[past].rename(None),
            check_exact=True,
        )
    with pytest.raises(ValueError, match="ascending"):
        q.ts_trading_day_index(values.iloc[::-1])


def test_five_observed_rows_are_not_five_non_suspended_sessions():
    close = panel(list(range(1, 67)))
    dates = close.index.get_level_values("datetime").unique()
    close = close.drop((dates[59], "A"))  # A was not a universe member on this day.
    active = pd.Series(True, index=close.index)
    active.loc[(dates[60], "A")] = False
    active.loc[(dates[62], "A")] = False
    location = (dates[64], "A")
    # Trusted reference for a different clock, not a supported generated-code operation.
    non_suspended_delay = close.loc[active].groupby(level="instrument").shift(5)
    observed_delay = q.ts_delay(close, 5)
    assert non_suspended_delay.loc[location] == close.loc[(dates[56], "A")]
    assert observed_delay.loc[location] == close.loc[(dates[58], "A")]
    masked_delay = q.ts_delay(close.where(active), 5)
    pd.testing.assert_index_equal(masked_delay.index, close.index)
    assert masked_delay.loc[location] == observed_delay.loc[location]
