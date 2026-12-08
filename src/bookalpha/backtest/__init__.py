"""Factor synthesis, backtest, and statistical evaluation interfaces."""

from __future__ import annotations

from .runner import run_alpha158_baseline, run_qlib_backtest
from .stats import compute_bh_fdr, compute_deflated_sharpe_ratio
from .synthesis import fit_synthesis, synthesize_factors

__all__ = [
    "compute_bh_fdr",
    "compute_deflated_sharpe_ratio",
    "fit_synthesis",
    "run_alpha158_baseline",
    "run_qlib_backtest",
    "synthesize_factors",
]
