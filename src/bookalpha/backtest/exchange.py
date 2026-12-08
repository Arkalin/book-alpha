"""Qlib exchange restriction for point-in-time index membership."""

from __future__ import annotations

from typing import Any

import pandas as pd
from qlib.backtest.exchange import Exchange  # type: ignore[import-untyped,import-not-found]


class UniverseExchange(Exchange):
    def __init__(self, *, eligible: pd.MultiIndex, **kwargs: Any) -> None:
        self._eligible = eligible.reorder_levels(["instrument", "datetime"])
        super().__init__(**kwargs)

    def get_quote_from_qlib(self) -> None:
        super().get_quote_from_qlib()
        # A stock can leave overnight. Block new purchases at that open, but
        # keep its actual quotes for liquidation and marking existing positions.
        self.quote_df.loc[~self.quote_df.index.isin(self._eligible), "limit_buy"] = True
