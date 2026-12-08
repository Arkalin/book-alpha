import numpy as np
import pandas as pd
import pytest

from bookalpha.backtest.metrics import factor_metrics, period_report
from bookalpha.schemas import SplitMode


def test_metrics_reconcile_to_net_wealth_and_initial_peak():
    dates = pd.bdate_range("2021-01-04", periods=3)
    report = pd.DataFrame(
        {
            "return": [-0.1, 0.05, -0.02],
            "cost": [0.01, 0.0, 0.02],
            "bench": [0.0, 0.02, 0.03],
            "turnover": [0.1, 0.0, 0.2],
        },
        index=dates,
    )
    idx = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["datetime", "instrument"])
    scores = pd.Series(np.tile([1.0, 2.0], 3), index=idx)
    metrics, daily = period_report(report, scores, scores, SplitMode.TRAIN, 5)
    assert metrics.max_drawdown == pytest.approx(-0.11)
    assert daily[0].drawdown == pytest.approx(-0.11)
    assert daily[-1].nav == pytest.approx(0.89 * 1.05 * 0.96)
    assert daily[-1].benchmark_nav == pytest.approx(1.02 * 1.03)
    assert daily[-1].excess_return == pytest.approx(-0.07)
    assert metrics.daily_turnover == pytest.approx(0.1)
    assert metrics.rank_ic == pytest.approx(1.0)
    assert metrics.icir is None
    assert metrics.quantile_5_monotonicity is None


def test_forward_spread_and_monotonicity_are_cross_sectional():
    dates = pd.bdate_range("2021-01-04", periods=3)
    idx = pd.MultiIndex.from_product([dates, range(10)], names=["datetime", "instrument"])
    ranks = pd.Series(np.tile(np.arange(10, dtype=float), 3), index=idx)
    metrics = factor_metrics(ranks, ranks / 100, horizon=5)
    assert metrics["quantile_5_monotonicity"] == pytest.approx(1.0)
    assert metrics["quantile_10_monotonicity"] == pytest.approx(1.0)
    assert metrics["long_short_annual_return"] == pytest.approx(0.08 * 252 / 5)
    assert factor_metrics(ranks, ranks * 0.0, 5)["ic"] is None
