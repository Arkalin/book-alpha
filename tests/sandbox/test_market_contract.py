"""Production market types and ragged membership at the worker boundary."""

import base64
import json

import numpy as np
import pandas as pd
import pytest
from tests.data.sample import make_sample

from bookalpha.config import load_experiment_config
from bookalpha.data.loader import load_market_data
from bookalpha.data.prepare import build_providers
from bookalpha.sandbox._protocol import decode_frame, dumps, encode_frame, prepare_frame
from bookalpha.sandbox.runner import execute_factor_in_sandbox
from bookalpha.testing import market


def test_worker_protocol_preserves_compact_numerics_and_unknown_limits():
    cfg = load_experiment_config("configs/ablations/full.yaml")
    frame = market.load_market_data(cfg.base).iloc[:3].copy()
    frame["close"] = np.asarray([0.12345678, np.nan, np.inf], dtype=np.float32)
    frame["vwap"] = np.asarray([0.123456789012345, np.nan, 2], dtype=np.float64)
    frame["is_limit_up"] = pd.array([True, False, pd.NA], dtype="boolean")
    frame["is_limit_down"] = pd.array([pd.NA, False, True], dtype="boolean")

    private = prepare_frame(frame)
    payload = json.loads(dumps(encode_frame(private)))
    columns = payload["columns"]
    assert columns["close"]["dtype"] == "<f4"
    assert len(base64.b64decode(columns["close"]["values"])) == 4 * len(frame)
    assert columns["vwap"]["dtype"] == "<f8"
    assert len(base64.b64decode(columns["vwap"]["values"])) == 8 * len(frame)
    assert base64.b64decode(columns["is_limit_up"]["values"]) == b"\x01\x00\x02"
    decoded = decode_frame(payload)
    assert not np.isinf(decoded["close"]).any()
    pd.testing.assert_frame_equal(decoded, private)
    assert decoded["is_limit_up"].iat[2] is pd.NA

    columns["is_suspended"]["values"] = columns["is_limit_up"]["values"]
    with pytest.raises(ValueError, match="Invalid boolean column"):
        decode_frame(payload)
    frame["is_suspended"] = pd.array([True, False, pd.NA], dtype="boolean")
    with pytest.raises(ValueError, match="Suspension status must be known"):
        prepare_frame(frame)


def test_real_qlib_sample_with_unknown_limit_reaches_real_worker(tmp_path):
    pytest.importorskip("qlib")
    cfg = make_sample(load_experiment_config("configs/ablations/full.yaml"), tmp_path)
    build_providers(cfg.base, include_test=False)
    frame = load_market_data(cfg.base)
    unknown = frame.is_limit_up.isna()
    assert unknown.any() and frame.loc[unknown, "close"].notna().all()
    code = "def compute_factor(df):\n    return df.close.where(~df.is_limit_up)"
    signal, report = execute_factor_in_sandbox(code, frame, config=cfg.evolution)
    assert report.passed, report.model_dump()
    assert signal is not None and signal.loc[unknown].isna().all()
    pd.testing.assert_series_equal(
        signal, frame.close.where(~frame.is_limit_up).astype(float), check_names=False
    )


def test_late_constituent_can_stay_in_warmup():
    cfg = load_experiment_config("configs/ablations/full.yaml")
    frame = market.load_market_data(cfg.base)
    symbol = frame.index.get_level_values("instrument")[0]
    late_symbol = "ZZ_LATE"
    late = frame.xs(symbol, level="instrument", drop_level=False).tail(2)
    late = late.rename(index={symbol: late_symbol}, level="instrument")
    panel = pd.concat([frame, late]).sort_index()
    code = (
        "from bookalpha.sandbox import quant_ops as ops\n"
        "def compute_factor(df):\n    return ops.ts_mean(df.close, 20)"
    )
    signal, report = execute_factor_in_sandbox(code, panel, config=cfg.evolution)
    assert report.passed, report.model_dump()
    assert report.dynamic_check.passed and report.health_check.coverage == 1.0
    assert signal is not None and signal.index.equals(panel.index)
    assert signal.xs(late_symbol, level="instrument").isna().all()
