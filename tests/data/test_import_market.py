from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scripts.import_market import _write_inputs

from bookalpha.config import load_base_config


def test_raw_units_and_effective_membership(tmp_path):
    config = load_base_config("configs/base.yaml")
    config.universe.generalization.clear()
    days = ["2016-01-04", "2016-01-05", "2023-12-29"]
    calendar = "\n".join(days) + "\n"
    root = tmp_path / "benchmark"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars/day.txt").write_text(calendar)
    quote = root / "features/sh000300"
    quote.mkdir(parents=True)
    np.array([0, 14, 15, 16], dtype="<f4").tofile(quote / "close.day.bin")
    interval = f"600000.SH\t{days[0]}\t{days[-1]}\n"
    stock = "cn_data/features/600000.SH"
    with ZipFile(tmp_path / "inputs.zip", "w") as z:
        z.writestr("cn_data/calendars/day.txt", calendar)
        for name in ("instruments/st", "industry/801010.SI", "instruments/all"):
            z.writestr(f"cn_data/{name}.txt", interval)
        for field, value in dict(
            open=10,
            high=11,
            low=9,
            close=10,
            vwap=10,
            volume=12,
            circ_mv=120,
            factor=1.2,
            up_limit=11,
            down_limit=9,
        ).items():
            z.writestr(
                f"{stock}/{field}.day.bin",
                np.array([0, value, np.nan, value], dtype="<f4").tobytes(),
            )
    output = tmp_path / "raw_market"
    output.mkdir()
    override = tmp_path / "effective.csv"
    override.write_text(
        "universe,instrument,start_date,end_date\ncsi300,SH600000,2016-01-05,2023-12-29\n"
    )
    with ZipFile(tmp_path / "inputs.zip") as archive:
        _write_inputs(output, config, archive, root, True, override)
    pool = pd.read_csv(output / "constituents.csv")
    assert pool.start_date.tolist() == ["2016-01-05"]
    bars = pd.read_csv(output / "daily/SH600000.csv")
    assert bars.is_suspended.tolist() == [0, 1, 0]
    assert bars.industry.eq("801010.SI").all()
    assert bars.is_st.eq(1).all()
    assert bars.iloc[0].turnover == pytest.approx(1200 * 10 / 1_200_000)
    assert bars.iloc[0].amount == 1200 * 10
