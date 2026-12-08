"""Bounded primitive-only worker protocol. Never deserialize an executable object."""

from __future__ import annotations

import base64
import json
from typing import Any

import numpy as np
import pandas as pd

from bookalpha.schemas import AVAILABLE_FIELDS

from .quant_ops import _index

MAX_PAYLOAD = 128 * 1024 * 1024
_LIMIT_FLAGS = {"is_limit_up", "is_limit_down"}
_UNKNOWN_FLAG = 2


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or not df.columns.is_unique:
        raise ValueError("Expected a DataFrame with unique columns")
    if not len(df) or not set(AVAILABLE_FIELDS) <= set(df.columns):
        raise ValueError("Missing causal fields or empty market panel")
    _index(df["close"])
    dates = df.index.get_level_values("datetime")
    names = df.index.get_level_values("instrument")
    if dates.tz is not None or any(not isinstance(v, str) or not v or len(v) > 128 for v in names):
        raise ValueError("Use naive timestamps and primitive nonempty instrument strings")
    frame = df.loc[:, list(AVAILABLE_FIELDS)].copy(deep=True)
    frame.attrs = {}
    for col in AVAILABLE_FIELDS:
        if col == "industry":

            def primitive(v: Any) -> bool:
                if v is pd.NA or v is pd.NaT:
                    return True
                return isinstance(v, (str, int, float, np.integer, np.floating, type(None))) and (
                    not isinstance(v, str) or len(v) <= 256
                )

            if not frame[col].map(primitive).all():
                raise ValueError("Industry values must be primitive strings or numbers")
        elif col.startswith("is_"):
            values = frame[col]
            allow_unknown = col in _LIMIT_FLAGS
            if (
                not pd.api.types.is_bool_dtype(values)
                and not values.map(
                    lambda v, allow_unknown=allow_unknown: (
                        isinstance(v, (bool, np.bool_)) or (allow_unknown and v is pd.NA)
                    )
                ).all()
            ):
                raise ValueError("Historical state fields must be boolean")
            if not allow_unknown and values.isna().any():
                raise ValueError("Suspension status must be known")
            nullable = allow_unknown and (
                isinstance(values.dtype, pd.BooleanDtype) or values.isna().any()
            )
            frame[col] = values.astype("boolean" if nullable else bool)
        elif not pd.api.types.is_numeric_dtype(frame[col]) or pd.api.types.is_complex_dtype(
            frame[col]
        ):
            raise ValueError("Market fields must be real numeric primitives")
        else:
            # Qlib already stores prices and exposures in float32. Do not double them on the wire.
            dtype = np.float32 if frame[col].dtype.name in {"float32", "Float32"} else np.float64
            frame[col] = frame[col].astype(dtype).replace([np.inf, -np.inf], np.nan)
    return frame


def _pack(values: np.ndarray) -> str:
    return base64.b64encode(values.tobytes()).decode("ascii")


def _unpack(value: str, dtype: str, count: int) -> np.ndarray:
    raw = base64.b64decode(value, validate=True)
    if len(raw) != np.dtype(dtype).itemsize * count:
        raise ValueError("Invalid numeric column length")
    return np.frombuffer(raw, dtype=dtype)


def encode_frame(frame: pd.DataFrame) -> dict[str, Any]:
    # Typed column buffers keep a realistic CSI500 panel below the bounded JSON envelope.
    index = frame.index.remove_unused_levels()
    columns: dict[str, Any] = {}
    for name in frame:
        if name == "industry":
            codes, unique = pd.factorize(frame[name], sort=False)
            columns[name] = {
                "codes": _pack(np.asarray(codes, dtype="<i4")),
                "unique": unique.tolist(),
            }
        elif name.startswith("is_"):
            columns[name] = {
                "nullable": isinstance(frame[name].dtype, pd.BooleanDtype),
                "values": _pack(frame[name].to_numpy(dtype="u1", na_value=_UNKNOWN_FLAG)),
            }
        else:
            dtype = "<f4" if frame[name].dtype == np.dtype("float32") else "<f8"
            columns[name] = {
                "dtype": dtype,
                "values": _pack(frame[name].to_numpy(dtype=dtype, na_value=np.nan)),
            }
    return {
        "count": len(frame),
        "dates": [v.isoformat() for v in index.levels[0]],
        "instruments": index.levels[1].tolist(),
        "date_codes": _pack(np.asarray(index.codes[0], dtype="<i4")),
        "instrument_codes": _pack(np.asarray(index.codes[1], dtype="<i4")),
        "columns": columns,
    }


def decode_frame(payload: dict[str, Any]) -> pd.DataFrame:
    count = payload["count"]
    if type(count) is not int or count < 1 or count > MAX_PAYLOAD // 4:
        raise ValueError("Invalid panel length")
    date_codes = _unpack(payload["date_codes"], "<i4", count)
    instrument_codes = _unpack(payload["instrument_codes"], "<i4", count)
    dates = pd.DatetimeIndex(payload["dates"])
    names = pd.Index(payload["instruments"])
    if (
        (date_codes < 0).any()
        or (date_codes >= len(dates)).any()
        or (instrument_codes < 0).any()
        or (instrument_codes >= len(names)).any()
    ):
        raise ValueError("Invalid index codes")
    index = pd.MultiIndex.from_arrays(
        [dates.take(date_codes), names.take(instrument_codes)], names=["datetime", "instrument"]
    )
    if set(payload["columns"]) != set(AVAILABLE_FIELDS):
        raise ValueError("Invalid worker feature columns")
    data = {}
    for name in AVAILABLE_FIELDS:
        column = payload["columns"][name]
        if name == "industry":
            codes = _unpack(column["codes"], "<i4", count)
            unique = np.asarray(column["unique"], dtype=object)
            if ((codes < -1) | (codes >= len(unique))).any():
                raise ValueError("Invalid industry codes")
            values = np.full(count, None, dtype=object)
            values[codes >= 0] = unique[codes[codes >= 0]]
            data[name] = values
        elif name.startswith("is_"):
            nullable = column["nullable"]
            if type(nullable) is not bool or (nullable and name not in _LIMIT_FLAGS):
                raise ValueError("Invalid flag nullability")
            flags = _unpack(column["values"], "u1", count)
            if (flags > (_UNKNOWN_FLAG if nullable else 1)).any():
                raise ValueError("Invalid boolean column")
            data[name] = (
                pd.arrays.BooleanArray(flags == 1, flags == _UNKNOWN_FLAG)
                if nullable
                else flags.astype(bool)
            )
        else:
            dtype = column["dtype"]
            if dtype not in ("<f4", "<f8"):
                raise ValueError("Invalid numeric column type")
            data[name] = _unpack(column["values"], dtype, count)
    return pd.DataFrame(data, index=index)


def dumps(payload: dict[str, Any]) -> bytes:
    result = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    if len(result) > MAX_PAYLOAD:
        raise ValueError("Worker payload exceeds 128 MiB")
    return result


def encode_signal(signal: pd.Series, expected_index: pd.Index) -> list[float | str | None]:
    if (
        not isinstance(signal, pd.Series)
        or not signal.index.equals(expected_index)
        or not pd.api.types.is_numeric_dtype(signal.dtype)
        or pd.api.types.is_complex_dtype(signal.dtype)
        or pd.api.types.is_bool_dtype(signal.dtype)
    ):
        raise ValueError("Health: expected real numeric Series with exact original index")
    values = signal.to_numpy(dtype=float, na_value=np.nan)
    return [None if np.isnan(v) else str(v) if np.isinf(v) else float(v) for v in values]
