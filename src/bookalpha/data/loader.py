"""Interfaces for loading and slicing market data."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bookalpha.schemas import SplitMode

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date
    from pathlib import Path

    import pandas as pd

    from bookalpha.config import BaseConfig


class FactorDataLock:
    def __init__(self, config: BaseConfig, mode: SplitMode = SplitMode.EVOLUTION) -> None:
        self.config = config
        self.mode = mode

    def slice_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError(
            "bookalpha.data.loader.FactorDataLock.slice_dataframe is not implemented yet "
            "(planned for M1)."
        )


def prepare_qlib_dataset(config: BaseConfig) -> Path:
    raise NotImplementedError(
        "bookalpha.data.loader.prepare_qlib_dataset is not implemented yet (planned for M1)."
    )


def load_market_data(
    config: BaseConfig,
    *,
    universe: str | None = None,
    mode: SplitMode = SplitMode.EVOLUTION,
) -> pd.DataFrame:
    raise NotImplementedError(
        "bookalpha.data.loader.load_market_data is not implemented yet (planned for M1)."
    )


def load_alpha158(
    config: BaseConfig,
    *,
    universe: str | None = None,
    mode: SplitMode = SplitMode.EVOLUTION,
) -> pd.DataFrame:
    """Return 158 named features on exactly the load_market_data index for this split."""
    raise NotImplementedError("bookalpha.data.loader.load_alpha158 is planned for M1.")


def compute_forward_returns(
    df: pd.DataFrame,
    *,
    horizons: Sequence[int] = (1, 2, 3, 5, 10, 20),
    valid_end_date: date | None = None,
) -> dict[int, pd.Series]:
    raise NotImplementedError(
        "bookalpha.data.loader.compute_forward_returns is not implemented yet (planned for M1)."
    )


def load_forward_returns(
    config: BaseConfig,
    *,
    universe: str | None = None,
    mode: SplitMode = SplitMode.EVOLUTION,
    horizons: Sequence[int] = (1, 2, 3, 5, 10, 20),
    market: pd.DataFrame | None = None,
) -> dict[int, pd.Series]:
    """Use split-local quotes even after a symbol leaves the membership panel."""
    raise NotImplementedError("bookalpha.data.loader.load_forward_returns is planned for M1.")
