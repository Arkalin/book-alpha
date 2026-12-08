"""Build local Qlib providers from point-in-time, unadjusted daily observations."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from bookalpha.config import BaseConfig
from bookalpha.schemas import AVAILABLE_FIELDS

BENCHMARKS = {"csi300": "SH000300", "csi500": "SH000905"}
_PRICE = ["open", "high", "low", "close"]
_NUMERIC = [
    *_PRICE,
    "volume",
    "amount",
    "turnover",
    "market_cap",
    "factor",
    "up_limit",
    "down_limit",
    "is_st",
    "is_suspended",
]


def _validate_keys(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    if frame.empty:
        raise ValueError(f"Empty input: {path}")
    if not frame.instrument.str.fullmatch(r"(SH|SZ|BJ)\d{6}").fillna(False).all():
        raise ValueError(f"Invalid instrument in {path} (expected e.g. SH600000)")
    for field in set(frame.columns) & {"datetime", "start_date", "end_date"}:
        frame[field] = pd.to_datetime(frame[field], format="%Y-%m-%d", errors="raise")
        if frame[field].isna().any():
            raise ValueError(f"Missing {field} in {path}")
    return frame


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=columns, dtype={"industry": str, "instrument": str})
    return _validate_keys(frame, path)


def _daily_batches(source: Path, temp: Path) -> Iterator[pd.DataFrame]:
    """Group complete instrument histories without retaining the whole equity market."""
    columns = ["datetime", "instrument", *_NUMERIC, "industry"]
    daily = source / "daily.csv"
    if not daily.is_file():
        files = sorted((source / "daily").glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"Missing {daily} or daily/*.csv; see docs/m1-data.md")
        for path in files:
            frame = _read(path, columns)
            if not frame.instrument.eq(path.stem).all():
                raise ValueError(f"Expected only {path.stem} rows in {path}")
            yield frame
        return
    # Rows in a single CSV can be in any order; deterministic buckets keep each stock together.
    for chunk in pd.read_csv(
        daily, usecols=columns, dtype={"industry": str, "instrument": str}, chunksize=50_000
    ):
        chunk = _validate_keys(chunk, daily)
        for bucket, batch in chunk.groupby(chunk.instrument.str[-4:].astype(int) % 64):
            path = temp / f"bucket_{bucket}.csv"
            batch.to_csv(path, mode="a", header=not path.exists(), index=False)
    for path in sorted(temp.glob("bucket_*.csv")):
        yield _read(path, columns)
        path.unlink()


def _stock_fields(raw: pd.DataFrame) -> pd.DataFrame:
    bars = raw.copy()
    if not bars[["is_st", "is_suspended"]].isin([0, 1]).all().all():
        raise ValueError("is_st and is_suspended must be 0 or 1 on every session")
    trading = bars.is_suspended.eq(0)
    bars["industry"] = bars.industry.str.strip().replace("", np.nan)
    for field in _NUMERIC:
        bars[field] = pd.to_numeric(bars[field], errors="raise")
    if (
        not np.isfinite(bars.loc[trading, [*_PRICE, "volume", "amount", "factor"]]).all().all()
        or np.isinf(bars[_NUMERIC]).any().any()
        or (bars.loc[trading, _PRICE + ["volume", "amount"]] <= 0).any().any()
        or (bars[["market_cap", "factor"]] <= 0).any().any()
        or (bars.loc[trading, ["turnover", "up_limit", "down_limit"]] < 0).any().any()
    ):
        raise ValueError("Invalid prices, volumes, limits, turnover, capitalisation or factor")
    upper, lower = bars.up_limit, bars.down_limit
    if (trading & ((upper.eq(0) != lower.eq(0)) | (lower > upper))).any():
        raise ValueError("Use official limits, or two explicit zeros for a no-limit session")
    for price, up_name, down_name in (
        ("close", "is_limit_up", "is_limit_down"),
        ("open", "open_limit_up", "open_limit_down"),
    ):
        for field, bound, at_limit in (
            (up_name, upper, bars[price].ge(upper - 1e-6)),
            (down_name, lower, bars[price].le(lower + 1e-6)),
        ):
            flag = (trading & bound.gt(0) & at_limit).astype(float)
            # Missing limits are unknown at the close and unexecutable at the open.
            bars[field] = flag.mask(trading & bound.isna(), 1.0 if price == "open" else np.nan)
    raw_vwap = bars.amount / bars.volume.where(bars.volume > 0)
    bars["vwap"] = raw_vwap * bars.factor
    bars[_PRICE] = bars[_PRICE].mul(bars.factor, axis=0)
    bars["volume"] = bars.volume / bars.factor
    bars["open"] = bars.open.where(trading)
    bars = bars.sort_values(["instrument", "datetime"])
    bars["change"] = bars.groupby("instrument").close.pct_change(fill_method=None)
    return bars


def _write_text(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_features(root: Path, bars: pd.DataFrame, calendar: pd.DatetimeIndex) -> list[str]:
    intervals = []
    for code, observations in bars.groupby("instrument", sort=True):
        dates = observations.set_index("datetime").sort_index()
        first, last = dates.index[[0, -1]]
        offset = calendar.get_loc(first)
        panel = dates.reindex(calendar[offset : calendar.get_loc(last) + 1])
        directory = root / "features" / str(code).lower()
        directory.mkdir(parents=True)
        for name in panel.columns.drop("instrument"):
            values = panel[name].to_numpy(dtype="<f4", na_value=np.nan)
            with (directory / f"{name}.day.bin").open("wb") as out:
                np.array([offset], dtype="<f4").tofile(out)
                values.tofile(out)
        intervals.append(f"{code}\t{first:%Y-%m-%d}\t{last:%Y-%m-%d}")
    return intervals


class _ProviderWriter:
    def __init__(
        self,
        root: Path,
        indices: pd.DataFrame,
        members: pd.DataFrame,
        universes: list[str],
        cutoff: pd.Timestamp,
        config: BaseConfig,
    ) -> None:
        self.root = root
        self.config = config
        self.cutoff = cutoff
        self.industries: dict[str, int] = {}
        index_rows = indices[indices.datetime.le(cutoff)].copy()
        self.calendar = pd.DatetimeIndex(index_rows.datetime.unique()).sort_values()
        periods = [config.splits.train, config.splits.valid]
        if root.name == "holdout":
            periods.append(config.splits.test)
        for period in periods:
            if self.calendar[self.calendar.slice_indexer(period.start_date, period.end_date)].empty:
                raise ValueError(f"No trading sessions in {period.start_date} to {period.end_date}")
        for symbol in {BENCHMARKS[u] for u in universes}:
            if len(index_rows[index_rows.instrument.eq(symbol)]) != len(self.calendar):
                raise ValueError(f"Missing benchmark on a trading day: {symbol}")
        (root / "calendars").mkdir(parents=True)
        (root / "instruments").mkdir()
        days = self.calendar.strftime("%Y-%m-%d").tolist()
        _write_text(root / "calendars/day.txt", days)
        # Right-hand boundary for Qlib's final daily bar. No quote lives on this date.
        sentinel = self.calendar[-1] + pd.offsets.BDay()
        _write_text(root / "calendars/day_future.txt", [*days, sentinel.strftime("%Y-%m-%d")])
        index_rows = index_rows.sort_values(["instrument", "datetime"])
        index_rows["change"] = index_rows.groupby("instrument").close.pct_change(fill_method=None)
        self.spans = _write_features(root, index_rows, self.calendar)

        self.members: dict[str, list[tuple[str, pd.Timestamp, pd.Timestamp]]] = {}
        self.intervals: dict[str, list[str]] = {u: [] for u in universes}
        relevant = members[members.universe.isin(universes)].sort_values("start_date")
        for (code, name), group in relevant.groupby(["instrument", "universe"]):
            if (group.start_date <= group.end_date.shift()).any() or (
                group.end_date < group.start_date
            ).any():
                raise ValueError(f"Overlapping or inverted membership for {code} in {name}")
            for row in group.itertuples():
                dates = self.calendar[self.calendar.slice_indexer(row.start_date, row.end_date)]
                if dates.empty:
                    continue
                self.members.setdefault(code, []).append((name, dates[0], dates[-1]))
        self.member_codes = frozenset(self.members)

    def write(self, stocks: pd.DataFrame) -> None:
        # Names first selected in Test must not enter the evolution provider's all.txt,
        # feature directories or industry dictionary via their earlier quote history.
        rows = stocks.loc[
            stocks.datetime.le(self.cutoff) & stocks.instrument.isin(self.member_codes)
        ].copy()
        if rows.empty:
            return
        if not rows.datetime.isin(self.calendar).all():
            raise ValueError("Daily observations and the benchmark trading calendar disagree")
        for code, group in rows.groupby("instrument"):
            for name, start, end in self.members.pop(code, []):
                sessions = self.calendar[self.calendar.slice_indexer(start, end)]
                if not sessions.isin(group.datetime).all():
                    raise ValueError(
                        f"Missing daily observation in {code} membership (include halts)"
                    )
                self.intervals[name].append(f"{code}\t{start:%Y-%m-%d}\t{end:%Y-%m-%d}")
        for name in rows.industry.dropna().unique():
            if name not in self.industries:
                self.industries[name] = len(self.industries)
        rows["industry"] = rows.industry.map(self.industries)
        fields = [
            *AVAILABLE_FIELDS,
            "factor",
            "change",
            "is_st",
            "open_limit_up",
            "open_limit_down",
        ]
        self.spans.extend(
            _write_features(self.root, rows[["datetime", "instrument", *fields]], self.calendar)
        )

    def finish(self) -> None:
        if self.members:
            raise ValueError(f"No daily observations for constituent {next(iter(self.members))}")
        for name, lines in self.intervals.items():
            if not lines:
                raise ValueError(f"No membership intervals for {name} in this provider")
            _write_text(self.root / "instruments" / f"{name}.txt", sorted(lines))
        _write_text(self.root / "instruments/all.txt", sorted(self.spans))
        metadata = {
            "splits": self.config.splits.model_dump(mode="json"),
            "industries": list(self.industries),
        }
        (self.root / "bookalpha.json").write_text(
            json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
        )


def build_providers(
    config: BaseConfig, *, source_dir: Path | None = None, include_test: bool = True
) -> Path:
    """Publish both providers together. An existing dataset is never partially overwritten."""
    source = source_dir or Path(config.paths.data_dir) / "raw_market"
    target = Path(config.paths.qlib_dir)
    if target.exists():
        raise FileExistsError(
            f"Dataset already exists: {target}. Choose a new qlib_dir to rebuild."
        )
    universes = list(dict.fromkeys([config.universe.primary, *config.universe.generalization]))
    if not config.universe.use_dynamic_constituents or not set(universes) <= BENCHMARKS.keys():
        raise ValueError("M1 expects dynamic csi300/csi500 universe membership")
    members = _read(
        source / "constituents.csv", ["universe", "instrument", "start_date", "end_date"]
    )
    indices = _read(source / "benchmarks.csv", ["datetime", "instrument", "close"])
    indices = indices[indices.instrument.isin([BENCHMARKS[u] for u in universes])]
    if indices.duplicated(["instrument", "datetime"]).any():
        raise ValueError("Duplicate benchmark instrument/date")
    if not np.isfinite(indices.close).all() or (indices.close <= 0).any():
        raise ValueError("Benchmark close prices must be positive and finite")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "dataset"
        providers = [
            _ProviderWriter(
                stage / name, indices, members, universes, pd.Timestamp(bounds.end_date), config
            )
            for name, bounds in (
                ("evolution", config.splits.valid),
                ("holdout", config.splits.test),
            )
            if name != "holdout" or include_test
        ]
        cutoff = max(p.cutoff for p in providers)
        for daily in _daily_batches(source, Path(temp)):
            daily = daily[daily.datetime.le(cutoff)]
            if daily.empty:
                continue
            if daily.duplicated(["instrument", "datetime"]).any():
                raise ValueError("Duplicate stock instrument/date")
            if daily.instrument.isin(BENCHMARKS.values()).any():
                raise ValueError("A benchmark is also present in the stock observations")
            stocks = _stock_fields(daily)
            for provider in providers:
                provider.write(stocks)
        for provider in providers:
            provider.finish()
        stage.rename(target)
    return target
