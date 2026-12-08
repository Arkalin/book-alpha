"""Actual numerical diagnosis, boundary isolation and evidence-aware acceptance."""

import numpy as np
import pandas as pd
import pytest

from bookalpha.diagnostics._metrics import (
    _quantiles,
    daily_corr,
    market_states,
    turnover_cost,
)
from bookalpha.diagnostics.engine import (
    FactorEvaluator,
    classify_decay_symptoms,
    compute_fitness_score,
    diagnose_factor,
    evaluate_accept_gate,
)
from bookalpha.schemas import (
    ASTMetrics,
    DecaySymptom,
    DiagnosisReport,
    DiagnosticEvidence,
    DynamicCheckResult,
    HealthCheckResult,
    SandboxReport,
    SplitMode,
)


@pytest.fixture(scope="session")
def evidence():
    return SandboxReport(
        passed=True,
        runtime_seconds=0.1,
        ast_metrics=ASTMetrics(passed=True, ast_nodes=100, max_depth=5, num_constants=2),
        dynamic_check=DynamicCheckResult(
            passed=True,
            truncation_passed=True,
            perturbation_passed=True,
            sample_instruments=32,
            sample_dates=200,
        ),
        health_check=HealthCheckResult(
            passed=True,
            index_aligned=True,
            is_numeric=True,
            coverage=1,
            min_cross_sectional_std=0.01,
        ),
    )


@pytest.fixture(scope="session")
def actual_report(experiment, market_panel, evidence):
    frame, labels = market_panel
    return FactorEvaluator(experiment).evaluate(
        frame.close / frame.open - 1, frame, labels, factor_id="known", sandbox_report=evidence
    )


def test_full_report(actual_report, experiment):
    report = actual_report
    assert report.train.rank_ic > 0.1 and report.valid.rank_ic > 0.1
    assert report.valid.style.resid_rank_ic > 0.05
    assert report.valid.temporal.rolling_120d_ic_slope is not None
    assert set(report.valid.horizon.horizon_rank_ic) == {1, 2, 3, 5, 10, 20}
    assert report.valid.regime.volatility_rank_ic
    assert report.valid.turnover_cost.tradable_rank_ic is None
    assert report.novelty.max_corr_alpha158 is None
    assert "proxy" in report.summary and "T+1" in report.summary
    assert report.fitness.complexity_penalty == pytest.approx(0.1)
    assert DiagnosisReport.model_validate_json(report.model_dump_json()) == report
    assert compute_fitness_score(report, experiment.evolution) == report.fitness
    assert evaluate_accept_gate(report, experiment.evolution) == report.gate


def test_alignment_and_test_isolation(experiment, market_panel):
    frame, labels = market_panel
    s = frame.close
    evaluator = FactorEvaluator(experiment)
    for bad in (s.iloc[1:], s.iloc[::-1]):
        with pytest.raises(ValueError, match="Misaligned|ascending"):
            evaluator.evaluate(bad, frame, labels)
    for mode in (SplitMode.TEST, SplitMode.TRAIN, SplitMode.VALID):
        with pytest.raises(ValueError, match="Test"):
            FactorEvaluator(experiment, mode=mode).evaluate(s, frame, labels)
    bad = frame.copy()
    bad.index = pd.MultiIndex.from_arrays(
        [
            bad.index.get_level_values("datetime") + pd.DateOffset(years=3),
            bad.index.get_level_values("instrument"),
        ],
        names=bad.index.names,
    )
    with pytest.raises(ValueError, match="Test"):
        evaluator.evaluate(s, bad, labels)
    with pytest.raises(ValueError, match="horizon"):
        evaluator.evaluate(s, frame, {5: labels[5]})
    with pytest.raises(ValueError, match="failed sandbox"):
        evaluator.evaluate(
            s, frame, labels, sandbox_report=SandboxReport(passed=False, runtime_seconds=0)
        )


def test_boundary_mask_and_repeatability(experiment, market_panel, evidence, actual_report):
    frame, labels = market_panel
    corrupted = {h: values.fillna(1e9) for h, values in labels.items()}
    repeated = FactorEvaluator(experiment).evaluate(
        frame.close / frame.open - 1, frame, corrupted, factor_id="known", sandbox_report=evidence
    )
    assert repeated == actual_report


def test_daily_correlations_are_local_and_degenerate_safe(market_panel):
    frame, _ = market_panel
    s = frame.close.iloc[:64]
    assert np.allclose(daily_corr(s, s**3, rank=True), 1)
    assert daily_corr(s, s * 0).empty
    assert daily_corr(s.iloc[:2], s.iloc[:2]).empty
    assert np.allclose(daily_corr(s, -s), -1)


def test_states_are_prefix_invariant(market_panel):
    frame, _ = market_panel
    part = frame.iloc[: 300 * 32]
    states = market_states(part)
    prefix = part.iloc[: 200 * 32]
    pd.testing.assert_frame_equal(market_states(prefix), states.iloc[:200])
    changed = part.copy()
    changed.iloc[200 * 32 :, changed.columns.get_loc("close")] *= 100
    changed.iloc[200 * 32 :, changed.columns.get_loc("amount")] *= 100
    pd.testing.assert_frame_equal(market_states(changed).iloc[:200], states.iloc[:200])


def test_orientation_uses_both_splits(experiment, market_panel, evidence):
    frame, labels = market_panel
    signal = frame.close / frame.open - 1
    negative = FactorEvaluator(experiment).evaluate(-signal, frame, labels, sandbox_report=evidence)
    assert negative.sign_flipped and negative.signal_sign == -1
    broken = signal.copy()
    valid = frame.index.get_level_values("datetime").year >= 2021
    broken.loc[valid] *= -1
    mismatch = FactorEvaluator(experiment).evaluate(broken, frame, labels, sandbox_report=evidence)
    assert not mismatch.sign_flipped and not mismatch.gate.sign_consistent
    assert DecaySymptom.SIGN_FLIP in mismatch.decay_symptoms and not mismatch.gate.passed
    assert negative.train == mismatch.train


def test_novelty_and_missing_evidence(experiment, market_panel, actual_report, evidence):
    frame, labels = market_panel
    signal = frame.close / frame.open - 1
    report = FactorEvaluator(experiment).evaluate(
        signal,
        frame,
        labels,
        pool_factors={"z": -signal, "a": signal},
        alpha158_factors={"copy": signal},
        sandbox_report=evidence,
    )
    assert report.novelty.max_pool_corr == pytest.approx(1)
    assert report.novelty.most_similar_factor_id == "a"
    assert report.novelty.max_corr_alpha158 == pytest.approx(1)
    assert not report.gate.redundancy_passed
    assert DecaySymptom.HIGH_REDUNDANCY in report.decay_symptoms
    without = diagnose_factor(signal, frame, labels, experiment)
    assert not without.gate.sandbox_passed and not without.gate.passed
    assert without.novelty.max_pool_corr == 0
    with pytest.raises(ValueError, match="Pool correlation unavailable"):
        FactorEvaluator(experiment).evaluate(
            signal, frame, labels, pool_factors={"bad": signal * 0}
        )
    copied = actual_report.model_copy(deep=True)
    copied.novelty.max_corr_alpha158 = 1
    assert evaluate_accept_gate(copied, experiment.evolution).passed == actual_report.gate.passed


def test_style_removes_size(experiment, market_panel, evidence):
    frame, labels = market_panel
    report = FactorEvaluator(experiment).evaluate(
        np.log(frame.market_cap), frame, labels, sandbox_report=evidence
    )
    assert report.valid.style.resid_rank_ic == 0
    assert not report.gate.resid_rank_ic_passed
    assert not report.gate.passed


def test_quantiles_preserve_ties(market_panel):
    frame, labels = market_panel
    small = frame.close.iloc[:32]
    q, mono = _quantiles(small, small, 5)
    assert mono == pytest.approx(1) and q["Q5"] > q["Q1"]
    assert _quantiles(small * 0, small, 5) == ({}, None)
    assert _quantiles(small.iloc[:4], small.iloc[:4], 5) == ({}, None)


def test_cost_monotonicity_and_auxiliary_flags(experiment, market_panel):
    frame, labels = market_panel
    # A short single-split sample is sufficient for hand-verifiable holdings.
    frame = frame.iloc[: 10 * 32].copy()
    labels = {h: s.loc[frame.index] for h, s in labels.items()}
    signal = frame.close / frame.open - 1
    ranks = daily_corr(signal, labels[5], rank=True)
    baseline = turnover_cost(signal, frame, labels, experiment, ranks, [])
    costly = experiment.model_copy(deep=True)
    costly.backtest.costs.buy_commission = 0.01
    costly.backtest.costs.sell_commission = 0.01
    result = turnover_cost(signal, frame, labels, costly, ranks, [])
    assert result.net_annual_return <= baseline.net_annual_return
    assert result.gross_annual_return == baseline.gross_annual_return
    assert baseline.top_n_daily_turnover > 0 and baseline.tradable_rank_ic is None
    for col in ("next_open_limit_up", "next_open_limit_down", "next_open_suspended"):
        frame[col] = False
    matched = turnover_cost(signal, frame, labels, experiment, ranks, [])
    assert matched.tradable_rank_ic == pytest.approx(ranks.mean())
    assert matched.limit_ic_loss == pytest.approx(0)


def test_gate_equalities_and_score(experiment, sample_diagnosis_report):
    report = sample_diagnosis_report
    report.evidence = DiagnosticEvidence(
        valid_primary_icir=True, valid_residual_ic=True, valid_quantile_5=True, sandbox=True
    )
    cfg = experiment.evolution
    report.gate.reasons = []
    report.gate.sandbox_passed = True
    report.valid.rank_ic = cfg.gate.min_valid_rank_ic
    report.valid.rank_icir = cfg.gate.min_valid_rank_icir
    report.valid.style.resid_rank_ic = cfg.gate.min_valid_resid_rank_ic
    report.novelty.max_pool_corr = cfg.gate.max_pool_corr
    gate = evaluate_accept_gate(report, cfg)
    assert gate.rank_ic_passed and gate.rank_icir_passed and gate.resid_rank_ic_passed
    assert not gate.redundancy_passed
    report.novelty.max_pool_corr -= 0.001
    assert evaluate_accept_gate(report, cfg).passed
    report.valid.distribution.long_excess_return = 0
    assert not evaluate_accept_gate(report, cfg).passed
    score = compute_fitness_score(report, cfg)
    assert score.total_score == pytest.approx(
        score.valid_rank_icir
        + score.resid_icir_bonus
        - score.decay_penalty
        - score.turnover_penalty
        - score.complexity_penalty
        - score.correlation_penalty
    )


def test_all_symptoms_and_boundaries(experiment, sample_diagnosis_report):
    r = sample_diagnosis_report
    r.evidence = DiagnosticEvidence(valid_residual_ic=True)
    t = experiment.evolution.symptom_thresholds
    r.temporal_comparison.rank_ic_retention_ratio = t.overfit_retention_min - 0.01
    r.temporal_comparison.sign_consistent = False
    r.valid.temporal.rolling_60d_ic_slope = t.temporal_slope_min - 0.01
    r.valid.horizon.half_life_days = t.fast_decay_halflife_max - 0.1
    r.valid.horizon.ar1_autocorr = t.slow_lag_ar1_min + 0.01
    r.valid.regime.volatility_rank_ic = {"high": -1, "low": 1}
    r.valid.style.resid_rank_ic = 0
    r.valid.style.industry_ic_shares = {"A": 1}
    r.valid.turnover_cost.sharpe_erosion = t.cost_sharpe_drop_max + 1
    r.valid.turnover_cost.limit_ic_loss = t.limit_ic_loss_max + 1
    r.valid.distribution.ic_rank_ic_gap = t.outlier_ic_gap_max + 1
    r.valid.distribution.long_excess_share = 0
    r.valid.distribution.quantile_5_monotonicity = 0
    r.novelty.max_pool_corr = 1
    assert classify_decay_symptoms(r, experiment.evolution) == list(DecaySymptom)
    r.temporal_comparison.rank_ic_retention_ratio = t.overfit_retention_min
    assert DecaySymptom.OVERFIT_DROP not in classify_decay_symptoms(r, experiment.evolution)
    r.valid.horizon.half_life_days = None
    r.valid.turnover_cost.sharpe_erosion = None
    r.valid.turnover_cost.limit_ic_loss = None
    assert not {
        DecaySymptom.FAST_HORIZON_DECAY,
        DecaySymptom.COST_EROSION,
        DecaySymptom.ILLIQUID_LIMIT_TRAP,
    } & set(classify_decay_symptoms(r, experiment.evolution))


def test_missing_required_metrics_cannot_pass_relaxed_thresholds(experiment, market_panel):
    frame, labels = market_panel
    from bookalpha.testing import market

    short_frame = market.load_market_data(experiment.base)
    short_labels = market.compute_forward_returns(short_frame)
    cfg = experiment.model_copy(deep=True)
    cfg.evolution.gate.min_valid_resid_rank_ic = 0
    partial = diagnose_factor(
        short_frame.close - short_frame.vwap,
        short_frame,
        short_labels,
        cfg,
        sandbox_report=SandboxReport(passed=True, runtime_seconds=0),
    )
    assert not partial.gate.passed and not partial.gate.sandbox_passed
    assert any("residual" in reason for reason in partial.gate.reasons)
    impossible = {h: s * 0 for h, s in labels.items()}
    with pytest.raises(ValueError, match="Insufficient"):
        diagnose_factor(frame.close, frame, impossible, experiment)


def test_hand_computed_portfolio_turnover(experiment, market_panel):
    frame, _ = market_panel
    frame = frame.iloc[: 3 * 32].copy()
    signal = pd.Series(np.tile(np.arange(32), 3), index=frame.index, dtype=float)
    labels = {
        1: pd.Series([0.01] * 32 + [0.02] * 32 + [0.03] * 32, index=frame.index),
        5: pd.Series(np.tile(np.linspace(-0.1, 0.1, 32), 3), index=frame.index),
    }
    cfg = experiment.model_copy(deep=True)
    cfg.backtest.strategies.csi300.topk = 2
    cfg.backtest.costs.buy_commission = 0.001
    cfg.backtest.costs.slippage = 0.002
    result = turnover_cost(signal, frame, labels, cfg, pd.Series(dtype=float), [])
    assert result.top_n_daily_turnover == pytest.approx(1 / 6)
    expected_gross = np.expm1(np.log1p([0.01, 0.02, 0.03]).mean() * 252)
    expected_net = np.expm1(np.log1p([0.007, 0.02, 0.03]).mean() * 252)
    assert result.gross_annual_return == pytest.approx(expected_gross)
    assert result.net_annual_return == pytest.approx(expected_net)


def test_real_m3_integration(experiment, market_panel):
    from bookalpha.sandbox.runner import execute_factor_in_sandbox

    frame, labels = market_panel
    code = "def compute_factor(df):\n    return df.close/df.open-1"
    signal, sandbox = execute_factor_in_sandbox(code, frame, config=experiment.evolution)
    assert sandbox.passed, sandbox.model_dump()
    report = FactorEvaluator(experiment).evaluate(signal, frame, labels, sandbox_report=sandbox)
    assert report.gate.sandbox_passed and report.valid.rank_ic > 0.1
    assert DiagnosisReport.model_validate_json(report.model_dump_json()) == report
    result, failed = execute_factor_in_sandbox(
        code.replace("df.close", "df.close.shift(-1)"), frame, config=experiment.evolution
    )
    assert result is None and not failed.passed


def test_liquidation_into_cash_still_pays_sell_cost(experiment, market_panel):
    frame, _ = market_panel
    frame = frame.iloc[: 3 * 32].copy()
    signal = pd.Series(np.tile(np.arange(32), 3), index=frame.index, dtype=float)
    signal.iloc[32:] = np.nan
    labels = {1: pd.Series(0.01, index=frame.index), 5: pd.Series(0.01, index=frame.index)}
    cfg = experiment.model_copy(deep=True)
    cfg.backtest.costs.buy_commission = 0.001
    cfg.backtest.costs.sell_commission = 0.002
    cfg.backtest.costs.slippage = 0.003
    cfg.backtest.costs.stamp_duty = 0.004
    result = turnover_cost(signal, frame, labels, cfg, pd.Series(dtype=float), [])
    expected = np.expm1(np.log1p([0.006, -0.009]).mean() * 252)
    assert result.net_annual_return == pytest.approx(expected)


def test_contradictory_sandbox_evidence_is_not_accepted(experiment, evidence):
    from bookalpha.diagnostics.engine import _sandbox_evidence

    report = evidence.model_copy(deep=True)
    report.dynamic_check.truncation_passed = False
    assert not _sandbox_evidence(report, experiment.evolution)
    report = evidence.model_copy(deep=True)
    report.health_check.inf_count = 1
    assert not _sandbox_evidence(report, experiment.evolution)


def test_measured_zero_residual_can_trigger_style_drift(actual_report, experiment):
    report = actual_report.model_copy(deep=True)
    assert report.evidence.valid_residual_ic
    report.valid.style.resid_rank_ic = 0
    assert DecaySymptom.STYLE_BETA_DRIFT in classify_decay_symptoms(report, experiment.evolution)
