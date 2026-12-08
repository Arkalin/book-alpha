"""Load point-in-time market panels and compute calendar-aligned forward labels."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from importlib import import_module
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np
import pandas as pd

from bookalpha.config import BaseConfig
from bookalpha.schemas import AVAILABLE_FIELDS, SplitMode

from .prepare import BENCHMARKS, build_providers

_test_access = ContextVar("bookalpha_frozen_test", default=False)
_provider_lock = RLock()  # Qlib maintains a process-global provider and expression cache.


@contextmanager
def frozen_test_access() -> Iterator[None]:
    """Open the Test provider explicitly in the independent frozen evaluation process."""
    token = _test_access.set(True)
    try:
        yield
    finally:
        _test_access.reset(token)


def _splits(mode: SplitMode) -> tuple[SplitMode, ...]:
    mode = SplitMode(mode)
    if mode == SplitMode.TEST and not _test_access.get():
        raise PermissionError("Test is sealed; use the frozen evaluation entry point")
    return (SplitMode.TRAIN, SplitMode.VALID) if mode == SplitMode.EVOLUTION else (mode,)


def _provider_dir(config: BaseConfig, mode: SplitMode) -> Path:
    _splits(mode)
    name = "holdout" if mode == SplitMode.TEST else "evolution"
    return Path(config.paths.qlib_dir).resolve() / name


@contextmanager
def qlib_provider(config: BaseConfig, mode: SplitMode) -> Iterator[Any]:
    """Select an isolated, prepared provider for the entire read/backtest operation."""
    directory = _provider_dir(config, mode)
    metadata = directory / "bookalpha.json"
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing prepared {directory.name} provider. Run prepare_data.py.")
    if json.loads(metadata.read_text(encoding="utf-8"))["splits"] != config.splits.model_dump(
        mode="json"
    ):
        raise ValueError("Prepared provider dates differ from the configured splits")
    ceiling = (
        config.splits.test.end_date if mode == SplitMode.TEST else config.splits.valid.end_date
    )
    calendar = (directory / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
    if not calendar or max(calendar) > ceiling.isoformat():
        raise ValueError(f"Provider calendar exceeds the {directory.name} boundary")
    qlib = import_module("qlib")
    with _provider_lock:

        def activate(path: Path) -> None:
            qlib.init(
                provider_uri=str(path),
                region="cn",
                kernels=1,
                expression_cache=None,
                dataset_cache=None,
                logging_level=logging.WARNING,
            )

        activate(directory)
        try:
            yield import_module("qlib.data").D
        finally:
            # Do not leave the process-wide Qlib handle pointing at held-out prices.
            if mode == SplitMode.TEST:
                activate(directory.parent / "evolution")


def _dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    if df.index.names != ["datetime", "instrument"] or not df.index.is_unique:
        raise ValueError("Expected a unique (datetime, instrument) MultiIndex")
    dates = df.index.get_level_values("datetime")
    if not isinstance(dates, pd.DatetimeIndex) or dates.hasnans:
        raise ValueError("datetime must contain non-null trading dates")
    return dates


class FactorDataLock:
    def __init__(self, config: BaseConfig, mode: SplitMode = SplitMode.EVOLUTION) -> None:
        self.config = config
        self.mode = mode

    def slice_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        dates = _dates(df)
        bounds = [getattr(self.config.splits, s.value) for s in _splits(self.mode)]
        mask = np.zeros(len(dates), dtype=bool)
        full_calendar = pd.DatetimeIndex(df.attrs.get("trading_calendar", dates.unique()))
        sessions = []
        for period in bounds:
            start, end = pd.Timestamp(period.start_date), pd.Timestamp(period.end_date)
            mask |= (dates >= start) & (dates <= end)
            sessions.extend(full_calendar[(full_calendar >= start) & (full_calendar <= end)])
        result = df.loc[mask, list(AVAILABLE_FIELDS)].sort_index().copy()
        result.attrs = {
            "train_end_date": self.config.splits.train.end_date,
            "valid_end_date": self.config.splits.valid.end_date,
            "splits": self.config.splits.model_dump(mode="json"),
            "trading_calendar": tuple(sorted(set(sessions))),
        }
        return result


def prepare_qlib_dataset(config: BaseConfig) -> Path:
    return build_providers(config)


def _read_features(
    config: BaseConfig, universe: str | None, mode: SplitMode, *, alpha: bool
) -> pd.DataFrame:
    universe = universe or config.universe.primary
    if not config.universe.use_dynamic_constituents or universe not in (
        config.universe.primary,
        *config.universe.generalization,
    ):
        raise ValueError(f"Unconfigured dynamic universe: {universe}")
    with qlib_provider(config, mode) as provider:
        if alpha:
            alpha_loader = import_module("qlib.contrib.data.loader").Alpha158DL
            fields, names = alpha_loader.get_feature_config()
            if len(fields) != 158 or len(set(names)) != 158:
                raise ValueError("Expected 158 distinct Qlib Alpha158 features")
        else:
            names = list(AVAILABLE_FIELDS)
            fields = [f"${name}" for name in names]
        calendar = pd.DatetimeIndex([])
        bounds = [getattr(config.splits, split.value) for split in _splits(mode)]
        for period in bounds:
            days = provider.calendar(str(period.start_date), str(period.end_date))
            if not len(days):
                raise ValueError(
                    f"No trading days between {period.start_date} and {period.end_date}"
                )
            calendar = calendar.append(pd.DatetimeIndex(days))
        start, end = str(bounds[0].start_date), str(bounds[-1].end_date)
        members = provider.list_instruments(provider.instruments(universe), start, end)
        row_dates, codes = [], []
        for code, spans in members.items():
            for first, last in spans:
                sessions = calendar[calendar.slice_indexer(first, last)]
                if len(sessions):
                    row_dates.append(sessions.to_numpy())
                    codes.append(np.repeat(code, len(sessions)))
        if not codes:
            raise ValueError(f"No {universe} observations in {mode}")
        index = pd.MultiIndex.from_arrays(
            [np.concatenate(row_dates), np.concatenate(codes)], names=["datetime", "instrument"]
        ).sort_values()
        # Fill in small instrument batches. Full CSI panels otherwise require multiple copies
        # of the 158-column matrix inside Qlib and again when sorting or concatenating splits.
        values = np.full((len(index), len(names)), np.nan, dtype=np.float32)
        symbols = sorted(members)
        for offset in range(0, len(symbols), 16):
            intervals = {code: members[code] for code in symbols[offset : offset + 16]}
            panel = provider.features(intervals, fields, start, end)
            positions = index.get_indexer(panel.index.reorder_levels(["datetime", "instrument"]))
            selected = positions >= 0  # Configured splits may have a gap.
            values[positions[selected]] = panel.to_numpy()[selected]
        frame = pd.DataFrame(values, index=index, columns=names)
    if not frame.index.is_unique:
        raise ValueError("Duplicate date/instrument rows from Qlib")
    if not alpha:
        meta = json.loads((_provider_dir(config, mode) / "bookalpha.json").read_text("utf-8"))
        frame["industry"] = frame.industry.map(dict(enumerate(meta["industries"])))
        if frame["is_suspended"].isna().any():
            raise ValueError("Missing point-in-time suspension status")
        frame["is_suspended"] = frame["is_suspended"].astype(bool)
        for field in ("is_limit_up", "is_limit_down"):
            frame[field] = frame[field].astype("boolean")
    frame.attrs.update(
        train_end_date=config.splits.train.end_date,
        valid_end_date=config.splits.valid.end_date,
        trading_calendar=tuple(calendar),
        splits=config.splits.model_dump(mode="json"),
    )
    return frame


def load_market_data(
    config: BaseConfig,
    *,
    universe: str | None = None,
    mode: SplitMode = SplitMode.EVOLUTION,
) -> pd.DataFrame:
    return _read_features(config, universe, mode, alpha=False)


def load_diagnostic_context(config: BaseConfig, market: pd.DataFrame) -> pd.DataFrame:
    """Read evaluator-only fields. Never expose next-open conditions to factor code."""
    dates = _dates(market)
    symbols = market.index.get_level_values("instrument")
    names = ["next_open_limit_up", "next_open_limit_down", "next_open_suspended"]
    periods = (config.splits.train, config.splits.valid)
    masks = [(dates >= str(p.start_date)) & (dates <= str(p.end_date)) for p in periods]
    if not np.logical_or.reduce(masks).all():
        raise ValueError("Diagnostic context accepts only Train and Valid dates")
    result = pd.DataFrame(index=market.index, columns=names, dtype="boolean")
    result["csi300_close"] = np.nan
    with qlib_provider(config, SplitMode.EVOLUTION) as provider:
        for period, rows in zip(periods, masks, strict=True):
            start, end = str(period.start_date), str(period.end_date)
            sessions = pd.DatetimeIndex(provider.calendar(start, end))
            if not rows.any():
                continue
            if not dates[rows].isin(sessions).all():
                raise ValueError("Diagnostic panel contains off-calendar dates")
            if "csi300" in (config.universe.primary, *config.universe.generalization):
                benchmark = provider.features([BENCHMARKS["csi300"]], ["$close"], start, end)
                close = benchmark["$close"].droplevel("instrument")
                result.loc[rows, "csi300_close"] = close.reindex(dates[rows]).to_numpy()
            # Match using the exchange calendar, not the next membership observation.
            # The final signal in each split deliberately has no matching session.
            next_day = pd.Series(sessions[1:], index=sessions[:-1])
            codes = symbols[rows].unique()
            for offset in range(0, len(codes), 32):
                batch = codes[offset : offset + 32]
                mask = rows & symbols.isin(batch) & dates.isin(next_day.index)
                if not mask.any():
                    continue
                quotes = provider.features(
                    batch.tolist(),
                    ["$open_limit_up", "$open_limit_down", "$is_suspended"],
                    start,
                    end,
                )
                lookup = pd.MultiIndex.from_arrays(
                    [symbols[mask], next_day.reindex(dates[mask])],
                    names=["instrument", "datetime"],
                )
                flags = quotes.reorder_levels(lookup.names).reindex(lookup)
                for source, name in zip(flags, names, strict=True):
                    result.loc[mask, name] = pd.array(flags[source], dtype="boolean")
    return result


def load_alpha158(
    config: BaseConfig,
    *,
    universe: str | None = None,
    mode: SplitMode = SplitMode.EVOLUTION,
) -> pd.DataFrame:
    """Return the named Qlib feature expressions on the point-in-time constituent index."""
    return _read_features(config, universe, mode, alpha=True)


def compute_forward_returns(
    df: pd.DataFrame,
    *,
    horizons: Sequence[int] = (1, 2, 3, 5, 10, 20),
    valid_end_date: date | None = None,
) -> dict[int, pd.Series]:
    dates = _dates(df)
    if any(isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 1 for h in horizons):
        raise ValueError("Every horizon must be a positive integer")
    calendar = pd.DatetimeIndex(df.attrs.get("trading_calendar", dates.unique())).sort_values()
    if not calendar.is_unique or not dates.isin(calendar).all():
        raise ValueError("Trading calendar must contain every observation exactly once")
    prices = df.open
    if "is_suspended" in df:
        prices = prices.where(~df.is_suspended.astype(bool))
    wide = prices.where(prices > 0).unstack("instrument").reindex(calendar)
    if valid_end_date is not None:
        wide.loc[wide.index > pd.Timestamp(valid_end_date)] = np.nan
    segment = np.zeros(len(calendar), dtype=int)
    for attr in ("train_end_date", "valid_end_date"):
        if attr in df.attrs:
            segment += calendar > pd.Timestamp(df.attrs[attr])
    groups = wide.groupby(segment)
    entry = groups.shift(-1)
    labels = {}
    row = calendar.get_indexer(dates)
    col = wide.columns.get_indexer(df.index.get_level_values("instrument"))
    for horizon in horizons:
        values = groups.shift(-horizon - 1).div(entry) - 1
        # Gather precisely the original ragged index, without materialising missing members.
        label = pd.Series(values.to_numpy()[row, col], index=df.index, name="open")
        label.attrs.update(df.attrs, horizon=int(horizon))
        labels[horizon] = label
    return labels


def load_forward_returns(
    config: BaseConfig,
    *,
    universe: str | None = None,
    mode: SplitMode = SplitMode.EVOLUTION,
    horizons: Sequence[int] = (1, 2, 3, 5, 10, 20),
    market: pd.DataFrame | None = None,
) -> dict[int, pd.Series]:
    """Evaluate member signals against actual future opens, including quotes after index exits.

    Pass the panel from load_market_data for the same split and universe to reuse its index.
    Returns contain membership-date observations only. Price data stays inside this operation.
    """
    splits = _splits(mode)
    if market is None:
        market = load_market_data(config, universe=universe, mode=mode)
    dates = _dates(market)
    start = str(getattr(config.splits, splits[0].value).start_date)
    end = str(getattr(config.splits, splits[-1].value).end_date)
    instruments = market.index.get_level_values("instrument")
    symbols = instruments.unique()
    target = {h: np.full(len(dates), np.nan, dtype=float) for h in horizons}
    with qlib_provider(config, mode) as provider:
        # Keep actual exchange sessions in the ICIR clock even across gaps between
        # configured periods. Only the requested split's quotes enter its labels.
        calendar_start = str(config.splits.train.start_date) if mode == SplitMode.TEST else start
        exchange_calendar = pd.DatetimeIndex(provider.calendar(calendar_start, end))
        in_split = np.zeros(len(exchange_calendar), dtype=bool)
        for split in splits:
            period = getattr(config.splits, split.value)
            in_split |= (exchange_calendar >= pd.Timestamp(period.start_date)) & (
                exchange_calendar <= pd.Timestamp(period.end_date)
            )
        sessions = exchange_calendar[in_split]
        if not dates.isin(sessions).all():
            raise ValueError("Market contains dates outside the requested split")
        metadata = {
            "trading_calendar": tuple(sessions),
            "splits": config.splits.model_dump(mode="json"),
            "train_end_date": config.splits.train.end_date,
            "valid_end_date": config.splits.valid.end_date,
        }
        for offset in range(0, len(symbols), 32):
            batch = symbols[offset : offset + 32].tolist()
            quote = provider.features(batch, ["$open"], start, end)
            quote = quote.rename(columns={"$open": "open"}).reorder_levels(
                ["datetime", "instrument"]
            )
            quote = quote.loc[quote.index.get_level_values("datetime").isin(sessions)]
            quote.attrs = metadata
            returns = compute_forward_returns(quote, horizons=horizons)
            positions = instruments.isin(batch)
            for h, result in returns.items():
                target[h][positions] = result.reindex(market.index[positions]).to_numpy()
    labels = {}
    for h, values in target.items():
        label = pd.Series(values, index=market.index, name="open")
        label.attrs.update(metadata, horizon=int(h), exchange_calendar=tuple(exchange_calendar))
        labels[h] = label
    return labels
