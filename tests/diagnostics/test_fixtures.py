import numpy as np
import pytest


def test_panel_and_labels(market_panel):
    frame, labels = market_panel
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert len(frame) == 600 * 32
    assert frame.index.get_level_values("datetime").max().year == 2023
    security = frame.xs("S00", level="instrument").iloc[:300]
    for h, label in labels.items():
        values = label.xs("S00", level="instrument").iloc[:300]
        assert values.iloc[0] == pytest.approx(
            security.open.iloc[h + 1] / security.open.iloc[1] - 1
        )
        assert values.tail(h + 1).isna().all()
        assert np.isfinite(values.iloc[: -h - 1]).all()
