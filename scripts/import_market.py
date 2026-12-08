"""Convert a joshuaxql/qlib_data archive and Qlib benchmark closes into M1 input CSVs."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bookalpha.config import BaseConfig, load_base_config
from bookalpha.data.prepare import BENCHMARKS


def _values(blob: bytes, calendar: pd.DatetimeIndex) -> pd.Series:
    values = np.frombuffer(blob, dtype="<f4")
    if len(values) < 2 or not 0 <= values[0] == int(values[0]) <= len(calendar) - len(values) + 1:
        raise ValueError("Invalid Qlib bin offset or length")
    start = int(values[0])
    return pd.Series(values[1:], index=calendar[start : start + len(values) - 1], dtype="float64")


def _intervals(archive: ZipFile, name: str) -> pd.DataFrame:
    with archive.open(f"cn_data/{name}.txt") as source:
        return pd.read_csv(
            source,
            sep="\t",
            names=["code", "start_date", "end_date"],
            parse_dates=["start_date", "end_date"],
        )


def _listed_members(
    archive: ZipFile,
    universes: list[str],
    dates: pd.DatetimeIndex,
    listing: pd.DataFrame,
    membership_csv: Path | None = None,
) -> pd.DataFrame:
    if membership_csv is None:
        members = pd.concat(
            [_intervals(archive, f"instruments/{u}").assign(universe=u) for u in universes],
            ignore_index=True,
        )
    else:
        members = pd.read_csv(membership_csv, parse_dates=["start_date", "end_date"])
        members = members.loc[members.universe.isin(universes)].copy()
        if (
            members.isna().any().any()
            or not members.instrument.str.fullmatch(r"(SH|SZ)\d{6}").all()
            or (members.start_date > members.end_date).any()
        ):
            raise ValueError("Invalid index constituent interval")
        members["code"] = members.instrument.str[2:] + "." + members.instrument.str[:2]
    # A published weight snapshot can persist beyond an instrument's delisting.
    if not members.code.isin(listing.index).all():
        raise ValueError("Index constituent missing from the source listing history")
    members["start_date"] = members.start_date.clip(lower=members.code.map(listing.start_date))
    members["end_date"] = members.end_date.clip(upper=members.code.map(listing.end_date))
    members = members[
        (members.end_date >= dates[0])
        & (members.start_date <= dates[-1])
        & (members.start_date <= members.end_date)
    ].copy()
    members["instrument"] = members.code.str[7:] + members.code.str[:6]
    return members


def _write_inputs(
    output: Path,
    config: BaseConfig,
    archive: ZipFile,
    benchmarks: Path,
    evolution_only: bool,
    membership_csv: Path | None = None,
) -> None:
    cal = pd.DatetimeIndex(archive.read("cn_data/calendars/day.txt").decode().splitlines())
    bench_cal = pd.DatetimeIndex((benchmarks / "calendars/day.txt").read_text().splitlines())
    end = config.splits.valid.end_date if evolution_only else config.splits.test.end_date
    if min(cal[-1], bench_cal[-1]).date() < pd.Timestamp(end).to_period("M").start_time.date():
        raise ValueError("Source calendars end before the final evaluation month")
    # Alpha158 includes 60-session rolling features and lagged inputs.
    dates = cal[
        max(
            0, cal.searchsorted(pd.Timestamp(config.splits.train.start_date)) - 65
        ) : cal.searchsorted(pd.Timestamp(end), side="right")
    ]
    universes = [config.universe.primary, *config.universe.generalization]
    listing = _intervals(archive, "instruments/all").set_index("code", verify_integrity=True)
    members = _listed_members(archive, universes, dates, listing, membership_csv)
    members[["universe", "instrument", "start_date", "end_date"]].to_csv(
        output / "constituents.csv", index=False
    )
    benchmarks_out = []
    for universe in universes:
        ticker = BENCHMARKS[universe]
        close_file = benchmarks / "features" / ticker.lower() / "close.day.bin"
        close = _values(close_file.read_bytes(), bench_cal).reindex(dates)
        if not (close > 0).all():
            raise ValueError(f"Missing index close for {ticker}")
        benchmarks_out.append(
            pd.DataFrame({"datetime": dates, "instrument": ticker, "close": close.to_numpy()})
        )
    pd.concat(benchmarks_out).to_csv(output / "benchmarks.csv", index=False)

    industry = pd.concat(
        [
            _intervals(archive, name.removeprefix("cn_data/")[:-4]).assign(industry=Path(name).stem)
            for name in archive.namelist()
            if name.startswith("cn_data/industry/") and name.endswith(".txt")
        ]
    ).groupby("code")
    special = _intervals(archive, "instruments/st").groupby("code")
    daily = output / "daily"
    daily.mkdir()
    for code, spans in members.groupby("code", sort=True):
        # Keep quotes after pool exits for Qlib to value and liquidate existing holdings.
        start = max(dates[0], listing.at[code, "start_date"])
        stop = min(dates[-1], listing.at[code, "end_date"])
        days = dates[(dates >= start) & (dates <= stop)]
        if days.empty:
            continue
        prices = pd.DataFrame(index=days)
        for field in (
            "open",
            "high",
            "low",
            "close",
            "vwap",
            "volume",
            "circ_mv",
            "up_limit",
            "down_limit",
            "factor",
        ):
            blob = archive.read(f"cn_data/features/{code}/{field}.day.bin")
            prices[field] = _values(blob, cal).reindex(days)
        prices["is_suspended"] = prices.close.isna().astype(int)
        prices["instrument"] = spans.instrument.iloc[0]
        prices["market_cap"] = prices.pop("circ_mv") * 10000
        prices["volume"] *= 100
        prices["amount"] = prices.pop("vwap") * prices.volume
        prices["turnover"] = prices.volume * prices.close / prices.market_cap
        prices["is_st"] = 0
        if code in special.groups:
            for row in special.get_group(code).itertuples():
                prices.loc[row.start_date : row.end_date, "is_st"] = 1
        prices["industry"] = pd.Series(index=days, dtype="object")
        if code in industry.groups:
            for row in industry.get_group(code).itertuples():
                prices.loc[row.start_date : row.end_date, "industry"] = row.industry
        prices.to_csv(
            daily / f"{prices.instrument.iloc[0]}.csv", index_label="datetime", float_format="%.10g"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Local cn_data.zip")
    parser.add_argument(
        "--benchmark-provider",
        required=True,
        type=Path,
        help="Standard Qlib provider with SH000300 and SH000905 closes",
    )
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--membership-csv",
        type=Path,
        help="Historical effective constituent intervals (same schema as "
        "constituents.csv); defaults to the archive's observed weight dates",
    )
    parser.add_argument("--evolution-only", action="store_true")
    args = parser.parse_args()
    config = load_base_config(args.config)
    target = Path(config.paths.data_dir) / "raw_market"
    if target.exists():
        parser.error(f"Output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp, ZipFile(args.archive) as archive:
        output = Path(temp) / "raw_market"
        output.mkdir()
        _write_inputs(
            output,
            config,
            archive,
            args.benchmark_provider,
            args.evolution_only,
            args.membership_csv,
        )
        output.rename(target)
    print(target)


if __name__ == "__main__":
    main()
