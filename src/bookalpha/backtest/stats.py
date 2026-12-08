"""Multiple-testing corrections used in the final evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from math import e, isfinite, sqrt

import numpy as np
from scipy.stats import norm


def compute_bh_fdr(p_values: Sequence[float], *, alpha: float = 0.05) -> list[bool]:
    """Benjamini–Hochberg step-up decisions, returned in the original order."""
    values = np.asarray(p_values, dtype=float)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if values.ndim != 1 or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ValueError("p_values must be a sequence of finite probabilities")
    if not values.size:
        return []
    ordered = np.sort(values)
    passing = ordered <= alpha * np.arange(1, values.size + 1) / values.size
    if not passing.any():
        return [False] * values.size
    return [bool(p <= ordered[passing][-1]) for p in values]


def compute_deflated_sharpe_ratio(
    sharpe: float,
    *,
    num_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    trial_sharpe_variance: float | None = None,
) -> float:
    """Bailey–López de Prado DSR, using per-observation Sharpe and Pearson kurtosis.

    Supply the cross-trial variance of Sharpe estimates when available. The
    default uses independent Gaussian trials with population Sharpe zero,
    whose approximate sampling variance is 1/(n_obs-1). With one trial DSR
    reduces to the probabilistic Sharpe ratio against zero.
    """
    if num_trials < 1 or n_obs < 2:
        raise ValueError("DSR requires at least one trial and two observations")
    if not all(map(isfinite, (sharpe, skewness, kurtosis))) or kurtosis < 1:
        raise ValueError("Sharpe and moments must be finite with Pearson kurtosis >= 1")
    variance = 1 / (n_obs - 1) if trial_sharpe_variance is None else trial_sharpe_variance
    if not isfinite(variance) or variance < 0:
        raise ValueError("trial_sharpe_variance must be finite and nonnegative")
    benchmark = 0.0
    if num_trials > 1:
        benchmark = sqrt(variance) * (
            (1 - np.euler_gamma) * norm.isf(1 / num_trials)
            + np.euler_gamma * norm.isf(1 / (e * num_trials))
        )
    noise = 1 - skewness * sharpe + (kurtosis - 1) * sharpe**2 / 4
    if noise <= 0:
        raise ValueError("Moments give a nonpositive Sharpe sampling variance")
    return float(norm.cdf((sharpe - benchmark) * sqrt((n_obs - 1) / noise)))
