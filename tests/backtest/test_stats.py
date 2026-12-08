import numpy as np
import pytest
from scipy.stats import norm

from bookalpha.backtest.stats import compute_bh_fdr, compute_deflated_sharpe_ratio


def test_bh_step_up_in_original_order():
    # 0.02 misses the first threshold 0.0125 but both 0.02 pass at rank 2.
    assert compute_bh_fdr([0.6, 0.02, 0.02, 0.9]) == [False, True, True, False]
    assert compute_bh_fdr([]) == []
    assert compute_bh_fdr([0.06]) == [False]
    with pytest.raises(ValueError):
        compute_bh_fdr([np.nan])


def test_deflated_sharpe_uses_daily_sharpe_and_pearson_kurtosis():
    sr, observations = 0.03, 252
    expected = norm.cdf(sr * np.sqrt((observations - 1) / (1 + sr**2 / 2)))
    assert compute_deflated_sharpe_ratio(sr, n_obs=observations, num_trials=1) == pytest.approx(
        expected
    )
    result = compute_deflated_sharpe_ratio(sr, n_obs=observations, num_trials=20)
    assert 0 < result < expected
    assert compute_deflated_sharpe_ratio(
        sr, n_obs=observations, num_trials=20, trial_sharpe_variance=0.0
    ) == pytest.approx(expected)
    with pytest.raises(ValueError):
        compute_deflated_sharpe_ratio(sr, n_obs=1, num_trials=1)
