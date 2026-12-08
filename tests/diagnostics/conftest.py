"""Deterministic long panels, independent of the scripted shared mock pipeline."""

import numpy as np
import pandas as pd
import pytest

from bookalpha.config import load_experiment_config


@pytest.fixture(scope="session")
def experiment():
    return load_experiment_config("configs/ablations/full.yaml")


@pytest.fixture(scope="session")
def market_panel(experiment):
    rng = np.random.default_rng(2026)
    panels = []
    label_parts = {h: [] for h in experiment.base.labels.diagnostic_horizons}
    for split in (experiment.base.splits.train, experiment.base.splits.valid):
        dates = pd.bdate_range(end=split.end_date, periods=300)
        names = [f"S{i:02d}" for i in range(32)]
        index = pd.MultiIndex.from_product([dates, names], names=["datetime", "instrument"])
        signal = rng.normal(size=(len(dates), len(names)))
        changes = rng.normal(0, 0.01, signal.shape)
        changes[2:] += 0.008 * signal[:-2]
        opening = 20 * np.exp(np.cumsum(changes, axis=0))
        frame = pd.DataFrame(index=index)
        frame["open"] = opening.ravel()
        frame["close"] = (opening * (1 + 0.002 * signal)).ravel()
        frame["vwap"] = frame.open
        frame["high"] = frame[["open", "close"]].max(axis=1) * 1.01
        frame["low"] = frame[["open", "close"]].min(axis=1) * 0.99
        frame["volume"] = rng.uniform(1e5, 1e6, len(index))
        frame["amount"] = frame.volume * frame.vwap
        frame["turnover"] = rng.uniform(0.001, 0.1, len(index))
        frame["market_cap"] = frame.close * np.tile(np.linspace(1e7, 1e9, len(names)), len(dates))
        frame["industry"] = np.tile([f"I{i % 4}" for i in range(len(names))], len(dates))
        for field in ("is_limit_up", "is_limit_down", "is_suspended"):
            frame[field] = False
        groups = frame.open.groupby(level="instrument")
        for h in label_parts:
            label_parts[h].append(groups.shift(-(h + 1)) / groups.shift(-1) - 1)
        panels.append(frame)
    return pd.concat(panels), {h: pd.concat(parts) for h, parts in label_parts.items()}
