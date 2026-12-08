"""Regressions for exchange-session, cross-sectional, and tradability metrics."""

import numpy as np
import pandas as pd
import pytest

from bookalpha.diagnostics._metrics import _quantiles, daily_corr, turnover_cost
from bookalpha.diagnostics.engine import FactorEvaluator


@pytest.mark.parametrize("scale", [1e100, 1e-100])
def test_pearson_is_invariant_to_finite_input_scales(scale):
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=2), list("ABCD")], names=["datetime", "instrument"]
    )
    signal = pd.Series([1, 3, 4, 10, 1, 3, 4, 10], index=index)
    target = pd.Series([4, 3, 5, 1, 9, 1, 6, 5], index=index)
    expected = daily_corr(signal, target)
    pd.testing.assert_series_equal(daily_corr(signal * scale, target * scale), expected)
    pd.testing.assert_series_equal(daily_corr(signal * scale, -signal * scale), expected * 0 - 1)


def test_quantile_excess_uses_the_full_finite_label_universe():
    index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2024-01-01")], list("ABCDEFGHIJK")], names=["datetime", "instrument"]
    )
    signal = pd.Series([1, 2, 3, 4, 5, 6, 7] + [np.nan] * 4, index=index)
    label = pd.Series(
        [-0.07, -0.06, -0.05, -0.04, -0.03, -0.02, -0.01, 0.07, 0.07, 0.07, np.inf],
        index=index,
    )
    returns, monotonicity = _quantiles(signal, label, 5)
    assert monotonicity == pytest.approx(1)
    assert returns["Q5"] == pytest.approx(-0.008)  # Top mean -0.015 minus full mean -0.007.


def test_label_mask_uses_exchange_sessions_even_when_membership_ends_early(
    experiment, market_panel
):
    dense, labels = market_panel
    dates = dense.index.get_level_values("datetime")
    instruments = dense.index.get_level_values("instrument")
    calendar = dates.unique()
    valid_start = pd.Timestamp(experiment.base.splits.valid.start_date)
    valid_dates = calendar[calendar >= valid_start]
    exit_day = valid_dates[-40]
    # One member exits early, and the final exchange session has no rows in the market panel.
    keep = ((dates <= exit_day) | (instruments != "S00")) & (dates != valid_dates[-1])
    market = dense.loc[keep].copy()
    market.attrs["trading_calendar"] = tuple(calendar)
    clean = {h: values.loc[market.index] for h, values in labels.items()}
    signal = market.close / market.open - 1
    supplied = {h: values.where(values.notna(), signal) for h, values in clean.items()}
    report = FactorEvaluator(experiment).evaluate(signal, market, supplied)
    signal = signal.loc[valid_start:] * report.signal_sign
    for h, values in clean.items():
        expected = daily_corr(signal, values.loc[valid_start:], rank=True).mean()
        assert report.valid.horizon.horizon_rank_ic[h] == pytest.approx(expected, abs=1e-12)


def test_limit_ic_uses_only_known_rows_and_comparable_dates(experiment):
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=2), list("ABCDE")], names=["datetime", "instrument"]
    )
    frame = pd.DataFrame(
        {
            "next_open_limit_up": pd.array(
                [False, False, False, True, pd.NA] + [pd.NA] * 5, dtype="boolean"
            ),
            "next_open_limit_down": False,
            "next_open_suspended": False,
        },
        index=index,
    )
    signal = pd.Series([1, 2, 3, 4, 5] * 2, index=index, dtype=float)
    label = pd.Series([3, 1, 2, 4, 0, 5, 4, 3, 2, 1], index=index, dtype=float)
    primary = experiment.base.labels.primary_horizon
    metrics = turnover_cost(
        signal,
        frame,
        {1: pd.Series(0.0, index=index), primary: label},
        experiment,
        daily_corr(signal, label, rank=True),
        [],
    )
    # On the first day, A-D have known flags and raw RankIC 0.4. Tradable A-C have -0.5.
    assert metrics.tradable_rank_ic == pytest.approx(-0.5)
    assert metrics.limit_ic_loss == pytest.approx(0.9)
