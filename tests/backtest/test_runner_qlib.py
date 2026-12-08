"""Exercise actual Qlib order matching, including asymmetric open-limit fills."""

import pandas as pd
import pytest

from bookalpha.backtest.runner import run_qlib_backtest
from bookalpha.config import load_experiment_config
from bookalpha.data.loader import load_market_data
from bookalpha.data.prepare import build_providers
from bookalpha.schemas import SplitMode, SynthesisMode


def test_qlib_next_open_directional_limits_and_costs(tmp_path):
    pytest.importorskip("qlib")
    cfg = load_experiment_config(
        "configs/ablations/full.yaml",
        {
            "base.paths.qlib_dir": str(tmp_path / "bin"),
            "base.universe.generalization": [],
            "backtest.strategies.csi300.topk": 1,
            "backtest.strategies.csi300.n_drop": 1,
        },
    )
    train = pd.bdate_range("2020-12-28", periods=4)
    valid = pd.bdate_range("2021-01-04", periods=8)
    dates = train.append(valid)
    a, b = "SH600000", "SZ000001"
    rows = []
    for day in dates:
        for code in [a, b]:
            # On valid[1] no order can fill. A is bought at the lower limit
            # on valid[2], trapped there on valid[3], and sold at the upper
            # limit on valid[4]. B is ST, suspended, then enters on valid[6].
            opening = 10.0
            if code == a and day in valid[[1, 4]]:
                opening = 11.0
            if code == a and day in valid[[2, 3]]:
                opening = 9.0
            rows.append(
                dict(
                    datetime=day,
                    instrument=code,
                    open=opening,
                    close=10,
                    high=max(10, opening),
                    low=min(10, opening),
                    volume=10_000,
                    amount=100_000,
                    market_cap=1e8,
                    industry="I",
                    turnover=0.1,
                    factor=1.0,
                    up_limit=11.0,
                    down_limit=9.0,
                    is_st=int(code == b and day in valid[[3, 4]]),
                    is_suspended=int(code == b and day == valid[5]),
                )
            )
    pd.DataFrame(rows).to_csv(tmp_path / "daily.csv", index=False)
    pd.DataFrame(
        [
            dict(universe="csi300", instrument=a, start_date=train[0], end_date=valid[6]),
            dict(universe="csi300", instrument=b, start_date=train[0], end_date=valid[-1]),
        ]
    ).to_csv(tmp_path / "constituents.csv", index=False)
    pd.DataFrame({"datetime": dates, "instrument": "SH000300", "close": 1000.0}).to_csv(
        tmp_path / "benchmarks.csv", index=False
    )
    build_providers(cfg.base, source_dir=tmp_path, include_test=False)
    frame = load_market_data(cfg.base, mode=SplitMode.VALID)
    signal = pd.Series(0.0, index=frame.index)
    for number, day in enumerate(valid):
        wanted = a if number in (0, 1, 6) else b
        if (day, wanted) in signal.index:
            signal.loc[(day, wanted)] = 1.0
    result = run_qlib_backtest(
        signal,
        exp_id="matching",
        config=cfg,
        universe="csi300",
        synthesis_mode=SynthesisMode.EQUAL_WEIGHT,
        split_mode=SplitMode.VALID,
    )
    daily = result.daily
    assert len(daily) == 8 and result.test is None
    assert daily[0].turnover == daily[1].turnover == 0
    bought = daily[2].turnover
    assert bought == pytest.approx(0.95, abs=0.001)
    buy_cost = cfg.backtest.costs.buy_commission + cfg.backtest.costs.slippage
    assert daily[2].nav == pytest.approx(1 + bought * (10 / 9 - 1 - buy_cost))
    assert daily[3].turnover == 0
    assert daily[4].turnover > 0 and daily[5].turnover == 0
    sell_cost = cfg.backtest.costs.sell_commission + cfg.backtest.costs.stamp_duty
    sell_cost += cfg.backtest.costs.slippage
    sold_value = bought * 11 / 9
    assert daily[4].nav == pytest.approx(1 - bought * (1 + buy_cost) + sold_value * (1 - sell_cost))
    assert daily[6].turnover == pytest.approx(0.95, abs=0.001)
    # A leaves the index overnight and cannot be repurchased on the final open.
    assert daily[7].turnover < 1
    assert all(p.benchmark_nav == 1 for p in daily)

def test_alpha158_baseline_uses_real_qlib_and_only_train_valid(tmp_path, monkeypatch):
    pytest.importorskip("qlib")
    pytest.importorskip("lightgbm")
    from tests.data.sample import make_sample

    from bookalpha.backtest.runner import run_alpha158_baseline

    cfg = make_sample(load_experiment_config("configs/ablations/full.yaml"), tmp_path)
    build_providers(cfg.base, include_test=False)
    monkeypatch.chdir(tmp_path)
    summary = run_alpha158_baseline(cfg, exp_id="baseline", universe="csi300")
    assert not (tmp_path / "qlib_cn" / "holdout").exists()
    assert summary.synthesis_mode == SynthesisMode.ALPHA158_BASELINE
    assert summary.test is None
    assert summary.train.rank_ic is not None and summary.valid.rank_ic is not None
    assert len(summary.feature_importance) == 158
    assert len(summary.daily) == 60
