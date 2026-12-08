"""Small, deterministic panels. No Qlib, external data, or Test dates."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

from bookalpha.config import BaseConfig
from bookalpha.schemas import AVAILABLE_FIELDS, SplitMode


def load_market_data(
    config: BaseConfig, *, universe: str | None = None, mode: SplitMode = SplitMode.EVOLUTION
) -> pd.DataFrame:
    if mode == SplitMode.TEST:
        raise ValueError("Test is unavailable in the offline demo")
    universe = universe or config.universe.primary
    panels = []
    for offset, split in enumerate((SplitMode.TRAIN, SplitMode.VALID)):
        if mode not in (split, SplitMode.EVOLUTION):
            continue
        bounds = getattr(config.splits, split.value)
        dates = pd.bdate_range(bounds.start_date, bounds.end_date)[-32:]
        names = [f"MOCK_{universe}_{i:02d}" for i in range(6)]
        index = pd.MultiIndex.from_product([dates, names], names=["datetime", "instrument"])
        rng = np.random.default_rng(config.random_seed + offset)
        frame = pd.DataFrame(index=index)
        frame["open"] = rng.uniform(10, 20, len(index))
        frame["close"] = frame.open * rng.uniform(0.97, 1.03, len(index))
        frame["high"] = np.maximum(frame.open, frame.close) * 1.01
        frame["low"] = np.minimum(frame.open, frame.close) * 0.99
        frame["volume"] = rng.integers(1000, 5000, len(index))
        frame["vwap"] = (frame.open + frame.close) / 2
        frame["amount"] = frame.volume * frame.vwap
        frame["turnover"] = frame.volume / 100000
        frame["market_cap"] = frame.close * 100000
        frame["industry"] = np.tile(["A", "B", "C"] * 2, len(dates))
        for i, field in enumerate(("is_limit_up", "is_limit_down", "is_suspended")):
            frame[field] = np.arange(len(index)) % 41 == i
        panels.append(frame)
    result = pd.concat(panels).loc[:, list(AVAILABLE_FIELDS)]
    # Keep the split boundary outside the 13 fields visible to factor code.
    result.attrs["train_end_date"] = config.splits.train.end_date
    return result


def load_alpha158(
    config: BaseConfig, *, universe: str | None = None, mode: SplitMode = SplitMode.EVOLUTION
) -> pd.DataFrame:
    if mode == SplitMode.EVOLUTION:
        return pd.concat(
            [
                load_alpha158(config, universe=universe, mode=split)
                for split in (SplitMode.TRAIN, SplitMode.VALID)
            ]
        )
    df = load_market_data(config, universe=universe, mode=mode)
    names = ["ROC5", *(f"mock_{i:03d}" for i in range(157))]
    seed = config.random_seed + (2 if mode == SplitMode.TRAIN else 3)
    values = np.random.default_rng(seed).normal(size=(len(df), 158))
    return pd.DataFrame(values, index=df.index, columns=names)


def compute_forward_returns(
    df: pd.DataFrame,
    *,
    horizons: Sequence[int] = (1, 2, 3, 5, 10, 20),
    valid_end_date: date | None = None,
) -> dict[int, pd.Series]:
    """Never shift across the synthetic Train/Valid boundary or beyond the cutoff."""
    prices = df["open"]
    dates = df.index.get_level_values("datetime")
    if valid_end_date is not None:
        prices = prices.where(dates <= pd.Timestamp(valid_end_date))
    keys = [df.index.get_level_values("instrument")]
    if "train_end_date" in df.attrs:
        keys.append(dates <= pd.Timestamp(df.attrs["train_end_date"]))
    groups = prices.groupby(keys)
    entry = groups.shift(-1)
    return {h: groups.shift(-(h + 1)) / entry - 1 for h in horizons}


def load_forward_returns(
    config: BaseConfig,
    *,
    universe: str | None = None,
    mode: SplitMode = SplitMode.EVOLUTION,
    horizons: Sequence[int] = (1, 2, 3, 5, 10, 20),
    market: pd.DataFrame | None = None,
) -> dict[int, pd.Series]:
    """Compute on full synthetic quotes, then select membership-date observations."""
    quotes = load_market_data(config, universe=universe, mode=mode)
    labels = compute_forward_returns(
        quotes, horizons=horizons, valid_end_date=config.splits.valid.end_date
    )
    if market is None:
        return labels
    return {h: label.loc[market.index] for h, label in labels.items()}
