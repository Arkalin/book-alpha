"""Regression checks on the production split and Qlib data paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.data.sample import make_sample

from bookalpha.config import load_experiment_config
from bookalpha.data import (
    FactorDataLock,
    compute_forward_returns,
    load_alpha158,
    load_forward_returns,
    load_market_data,
    prepare_qlib_dataset,
)
from bookalpha.data.loader import frozen_test_access, load_diagnostic_context, qlib_provider
from bookalpha.data.prepare import build_providers
from bookalpha.schemas import AVAILABLE_FIELDS, SplitMode


def test_label_trading_calendar_sparse_memberships_and_purge():
    days = pd.bdate_range("2022-01-03", periods=12)
    index = pd.MultiIndex.from_product([days, ["A", "B"]], names=["datetime", "instrument"])
    frame = pd.DataFrame({"open": np.arange(len(index), dtype=float) + 1}, index=index)
    frame = frame.drop([(days[2], "A"), (days[5], "A"), (days[5], "B")]).sample(frac=1)
    frame.attrs.update(train_end_date=days[6].date(), trading_calendar=tuple(days))
    labels = compute_forward_returns(frame, horizons=(1, 3), valid_end_date=days[10].date())
    assert labels[1].index.equals(frame.index)
    assert np.isnan(labels[1][(days[0], "A")])  # Exit is missing; do not jump to next row.
    assert labels[1][(days[0], "B")] == pytest.approx(6 / 4 - 1)
    assert np.isnan(labels[1][(days[3], "B")])  # Missing whole-market day.
    assert np.isnan(labels[1][(days[6], "B")])  # Train cannot use Valid.
    assert labels[1][(days[7], "A")] == pytest.approx(19 / 17 - 1)
    assert np.isnan(labels[1][(days[9], "A")])  # Beyond explicit cut-off.
    assert labels[3].attrs["horizon"] == 3
    with pytest.raises(ValueError, match="positive"):
        compute_forward_returns(frame, horizons=[0])


def test_physical_provider_and_lock(tmp_path):
    cfg = make_sample(load_experiment_config("configs/ablations/full.yaml"), tmp_path).base
    root = build_providers(cfg, include_test=False)
    assert not (root / "holdout").exists()
    last = cfg.splits.valid.end_date.isoformat()
    assert (root / "evolution/calendars/day.txt").read_text().splitlines()[-1] == last
    assert all(
        line.split()[-1] <= last
        for line in (root / "evolution/instruments/csi300.txt").read_text().splitlines()
    )
    with pytest.raises(FileExistsError):
        prepare_qlib_dataset(cfg)
    with pytest.raises(PermissionError, match="Test"):
        load_market_data(cfg, mode=SplitMode.TEST)
    days = pd.DatetimeIndex([cfg.splits.train.start_date, cfg.splits.test.end_date])
    mi = pd.MultiIndex.from_product([days, ["SH600000"]], names=["datetime", "instrument"])
    mixed = pd.DataFrame(42, index=mi, columns=[*AVAILABLE_FIELDS, "next_open_suspended"])
    mixed.attrs["extra"] = "sensitive"
    locked = FactorDataLock(cfg).slice_dataframe(mixed)
    assert locked.index.tolist() == [(days[0], "SH600000")]
    assert tuple(locked.columns) == AVAILABLE_FIELDS
    assert "extra" not in locked.attrs and locked.attrs["trading_calendar"] == (days[0],)
    with (root / "evolution/calendars/day.txt").open("a") as day_file:
        day_file.write(cfg.splits.test.start_date.isoformat() + "\n")
    with pytest.raises(ValueError, match="boundary"):
        load_market_data(cfg)


def test_failed_preparation_is_retryable(tmp_path):
    cfg = make_sample(load_experiment_config("configs/ablations/full.yaml"), tmp_path).base
    path = tmp_path / "raw_market/daily.csv"
    original = path.read_bytes()
    bars = pd.read_csv(path).iloc[1:]
    bars.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing daily"):
        prepare_qlib_dataset(cfg)
    assert not Path(cfg.paths.qlib_dir).exists()
    path.write_bytes(original)
    prepare_qlib_dataset(cfg)


def test_symbol_first_selected_in_test_is_absent_from_evolution_provider(tmp_path):
    cfg = make_sample(load_experiment_config("configs/ablations/full.yaml"), tmp_path).base
    path = tmp_path / "raw_market/constituents.csv"
    spans = pd.read_csv(path)
    mask = spans.instrument.eq("SH600006")
    spans.loc[mask, "start_date"] = cfg.splits.test.start_date.isoformat()
    spans.to_csv(path, index=False)
    root = prepare_qlib_dataset(cfg)
    assert "SH600006" not in (root / "evolution/instruments/all.txt").read_text()
    assert not (root / "evolution/features/sh600006").exists()
    assert (root / "holdout/features/sh600006/open.day.bin").exists()


def test_real_alpha_and_market_are_aligned(tmp_path):
    pytest.importorskip("qlib")
    cfg = make_sample(load_experiment_config("configs/ablations/full.yaml"), tmp_path).base
    prepare_qlib_dataset(cfg)
    frame = load_market_data(cfg)
    private = load_diagnostic_context(cfg, frame)
    assert private.index.equals(frame.index)
    assert not set(private) & set(AVAILABLE_FIELDS)
    days = frame.index.unique("datetime")
    assert private.loc[(days[0], "SH600000"), "next_open_limit_up"]
    assert private.loc[(days[2], "SH600000"), "next_open_suspended"]
    assert private.csi300_close.groupby(level="datetime").first().tolist() == list(range(900, 960))
    assert private.loc[[days[29], days[-1]]].filter(like="next_open").isna().all().all()
    features = load_alpha158(cfg)
    assert features.index.equals(frame.index)
    assert len(features.columns) == len(set(features.columns)) == 158
    assert "ROC5" in features and "OPEN0" in features
    assert tuple(frame.columns) == AVAILABLE_FIELDS
    dates = frame.index.unique("datetime")
    symbol = "SH600000"
    first = frame.loc[(dates[0], symbol)]
    assert first.open == pytest.approx(24)
    assert first.volume == pytest.approx(50_000)
    assert first.vwap * first.volume == pytest.approx(first.amount)
    assert first.industry == "SW_0" and frame.loc[(dates[5], symbol), "industry"] == "SW_new"
    assert frame.loc[(dates[3], symbol), "is_suspended"]
    assert pd.isna(frame.loc[(dates[2], symbol), "is_limit_up"])
    assert (dates[0], "SH600007") not in frame.index and (dates[4], "SH600007") in frame.index
    assert dates[-1].date() == cfg.splits.valid.end_date
    with qlib_provider(cfg, SplitMode.VALID) as data:
        flags = data.features(
            [symbol], ["$open_limit_up"], str(dates[1].date()), str(dates[2].date())
        )
        assert flags.iloc[:, 0].tolist() == [1, 1]
    labels = compute_forward_returns(frame, horizons=(5,))
    assert labels[5].xs(symbol, level="instrument").iloc[24:30].isna().all()
    with frozen_test_access():
        test = load_market_data(cfg, mode=SplitMode.TEST)
        assert test.index.unique("datetime")[0].date() == cfg.splits.test.start_date
    with pytest.raises(PermissionError):
        load_alpha158(cfg, mode=SplitMode.TEST)


@pytest.mark.parametrize("mode", [SplitMode.TRAIN, SplitMode.VALID])
def test_labels_can_mature_after_dynamic_exit(tmp_path, mode):
    pytest.importorskip("qlib")
    cfg = make_sample(load_experiment_config("configs/ablations/full.yaml"), tmp_path).base
    path = tmp_path / "raw_market/constituents.csv"
    members = pd.read_csv(path)
    symbol = "SH600003"
    period = getattr(cfg.splits, mode.value)
    days = pd.bdate_range(period.start_date, period.end_date)
    members.loc[(members.universe == "csi300") & (members.instrument == symbol), "end_date"] = days[
        15
    ].strftime("%Y-%m-%d")
    members.to_csv(path, index=False)
    build_providers(cfg, include_test=False)
    frame = load_market_data(cfg, mode=mode)
    assert (days[16], symbol) not in frame.index
    horizons = (1, cfg.labels.primary_horizon)
    labels = load_forward_returns(cfg, mode=mode, market=frame, horizons=horizons)
    combined = load_forward_returns(cfg, mode=SplitMode.EVOLUTION, horizons=horizons)
    bars = pd.read_csv(tmp_path / "raw_market/daily.csv").query("instrument == @symbol")
    opens = bars.set_index(pd.to_datetime(bars.datetime)).open
    for h in horizons:
        assert labels[h].index.equals(frame.index)
        pd.testing.assert_series_equal(labels[h], combined[h].loc[days[0] : days[-1]])
        for signal in (14, 15):
            assert labels[h].loc[(days[signal], symbol)] == pytest.approx(
                opens.loc[days[signal + h + 1]] / opens.loc[days[signal + 1]] - 1, abs=2e-7
            )
        assert labels[h].loc[days[-h - 1] :].isna().all()
