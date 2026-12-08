"""Generate tiny exchange calendars, changing membership and point-in-time daily observations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bookalpha.config import ExperimentConfig


def make_sample(config: ExperimentConfig, directory: Path) -> ExperimentConfig:
    document = config.model_dump(mode="json")
    days = pd.bdate_range("2020-01-02", periods=90)
    pdays = list(zip(days[::30], days[29::30], strict=True))
    for split, (first, last) in zip(("train", "valid", "test"), pdays, strict=True):
        document["base"]["splits"][split] = {
            "start_date": str(first.date()),
            "end_date": str(last.date()),
        }
    document["base"]["paths"].update(
        data_dir=str(directory),
        qlib_dir=str(directory / "qlib_cn"),
        runs_dir=str(directory / "runs"),
    )
    cfg = ExperimentConfig.model_validate(document)
    source = directory / "raw_market"
    source.mkdir(parents=True)
    frames = []
    members = []
    for i in range(8):
        code = f"SH60000{i}"
        dates = np.arange(len(days))
        price = 12 + np.sin(dates / (2 + i) + i) + dates * (0.003 * i)
        raw = pd.DataFrame(
            {
                "datetime": days,
                "instrument": code,
                "open": price,
                "high": price * 1.02,
                "low": price * 0.98,
                "close": price * 1.01,
                "volume": 100_000,
                "amount": price * 100_000,
                "turnover": 0.02,
                "market_cap": 1e7 + 1e5 * i * price,
                "factor": 2,
                "industry": f"SW_{i % 2}",
                "up_limit": price * 1.10,
                "down_limit": price * 0.90,
                "is_st": 0,
                "is_suspended": 0,
            }
        )
        if i == 0:
            raw.loc[1, "up_limit"] = raw.loc[1, "open"]  # Upper limit on the raw-price scale.
            raw.loc[2, ["up_limit", "down_limit"]] = np.nan
            raw.loc[3, "is_suspended"] = 1
            raw.loc[3, ["open", "high", "low", "volume", "amount", "industry"]] = np.nan
            raw.loc[5:, "industry"] = "SW_new"
        frames.append(raw)
        for name in ("csi300", "csi500"):
            start = days[4] if i == 7 and name == "csi300" else days[0]
            members.append((name, code, start, days[-1]))
    pd.concat(frames, ignore_index=True).to_csv(source / "daily.csv", index=False)
    pd.DataFrame(members, columns=["universe", "instrument", "start_date", "end_date"]).to_csv(
        source / "constituents.csv", index=False
    )
    pd.concat(
        [
            pd.DataFrame(
                {"datetime": days, "instrument": code, "close": 900 + np.arange(len(days))}
            )
            for code in ("SH000300", "SH000905")
        ]
    ).to_csv(source / "benchmarks.csv", index=False)
    return cfg
