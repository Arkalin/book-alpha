"""Review regressions for missing evidence, cost accounting and regression inputs."""

import numpy as np
import pandas as pd
import pytest

from bookalpha.diagnostics._metrics import turnover_cost
from bookalpha.diagnostics.engine import (
    FactorEvaluator,
    classify_decay_symptoms,
    evaluate_accept_gate,
)
from bookalpha.sandbox.quant_ops import cs_neutralize
from bookalpha.schemas import DecaySymptom, DiagnosisReport
from bookalpha.testing import market


@pytest.mark.parametrize("missing_day", [0, 9])
def test_missing_held_return_does_not_turn_fees_into_zero(experiment, market_panel, missing_day):
    frame, _ = market_panel
    frame = frame.iloc[: 25 * 32].copy()
    signal = pd.Series(np.tile(np.arange(32), 25), index=frame.index, dtype=float)
    returns = pd.Series(0.0, index=frame.index)
    config = experiment.model_copy(deep=True)
    config.backtest.strategies.csi300.topk = 1
    labels = {1: returns, 5: returns}
    baseline = turnover_cost(signal, frame, labels, config, pd.Series(dtype=float), [])
    assert baseline.net_annual_return < 0 and baseline.gross_annual_return == 0
    missing = returns.copy()
    missing.iloc[missing_day * 32 + 31] = np.nan
    notes = []
    report = turnover_cost(
        signal, frame, {1: missing, 5: returns}, config, pd.Series(dtype=float), notes
    )
    assert report.top_n_daily_turnover == baseline.top_n_daily_turnover
    assert report.net_annual_return is None and report.gross_annual_return is None
    assert report.net_sharpe is None and report.sharpe_erosion is None
    assert any("missing held returns" in s.lower() for s in notes)
    fees = config.backtest.costs.buy_commission + config.backtest.costs.slippage
    assert any(f"estimated trading fees {fees:.8g}" in s for s in notes)


def test_cost_window_excludes_trailing_missing_labels_before_trading(experiment, market_panel):
    frame, _ = market_panel
    frame = frame.iloc[: 25 * 32]
    signal = pd.Series(np.tile(np.arange(32), 25), index=frame.index, dtype=float)
    returns = pd.Series(0.0, index=frame.index)
    returns.iloc[-2 * 32 :] = np.nan
    notes = []
    result = turnover_cost(
        signal, frame, {1: returns, 5: returns}, experiment, pd.Series(dtype=float), notes
    )
    reference = turnover_cost(
        signal.iloc[: -2 * 32],
        frame.iloc[: -2 * 32],
        {1: returns.iloc[: -2 * 32], 5: returns.iloc[: -2 * 32]},
        experiment,
        pd.Series(dtype=float),
        [],
    )
    assert result == reference
    assert any("excluded before forming holdings" in s for s in notes)


def test_missing_residual_does_not_trigger_style_drift(experiment):
    frame = market.load_market_data(experiment.base)
    labels = market.compute_forward_returns(frame)
    report = FactorEvaluator(experiment).evaluate(frame.close - frame.vwap, frame, labels)
    assert "Missing valid residual" in report.summary
    assert DecaySymptom.STYLE_BETA_DRIFT not in report.decay_symptoms
    assert not report.gate.passed
    restored = DiagnosisReport.model_validate_json(report.model_dump_json())
    assert DecaySymptom.STYLE_BETA_DRIFT not in classify_decay_symptoms(
        restored, experiment.evolution
    )
    assert not evaluate_accept_gate(restored, experiment.evolution).passed


@pytest.mark.parametrize("modifier", [lambda x: x.iloc[1:], lambda x: x.iloc[::-1]])
def test_each_extra_exposure_is_validated_before_concat(market_panel, modifier):
    frame, _ = market_panel
    signal = frame.close.iloc[:64]
    industry = frame.industry.loc[signal.index]
    size = np.log(frame.market_cap.loc[signal.index])
    with pytest.raises(ValueError, match="Misaligned|ascending"):
        cs_neutralize(signal, industry, size, [signal, modifier(signal)])


def test_infinite_exposures_use_same_complete_cases(experiment, market_panel):
    frame, labels = market_panel
    altered = frame.copy()
    selected = altered.index.get_level_values("instrument") == "S00"
    altered.loc[selected, "market_cap"] = np.inf
    report = FactorEvaluator(experiment).evaluate(
        altered.close / altered.open - 1, altered, labels, sandbox_report=None
    )
    assert np.isfinite(report.valid.style.resid_rank_ic)
    assert np.isfinite(report.valid.style.resid_rank_icir)
    assert report.evidence.valid_residual_ic


def test_gate_and_symptoms_do_not_depend_on_display_text(experiment, market_panel):
    frame = market.load_market_data(experiment.base)
    report = FactorEvaluator(experiment).evaluate(
        frame.close - frame.vwap, frame, market.compute_forward_returns(frame)
    )
    expected = evaluate_accept_gate(report, experiment.evolution)
    report.summary = "不可估计的残差信号"
    report.gate.reasons = []
    actual = evaluate_accept_gate(report, experiment.evolution)
    assert actual == expected
    assert DecaySymptom.STYLE_BETA_DRIFT not in classify_decay_symptoms(
        report, experiment.evolution
    )


def test_legacy_report_without_evidence_loads_but_cannot_reaccept(
    sample_diagnosis_report, experiment
):
    payload = sample_diagnosis_report.model_dump(mode="json")
    payload.pop("evidence", None)
    restored = DiagnosisReport.model_validate(payload)
    assert restored.evidence is None
    assert not evaluate_accept_gate(restored, experiment.evolution).passed
