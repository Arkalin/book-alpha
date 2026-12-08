"""Verify the producers and their offline substitutes have the same public boundaries."""

from inspect import signature

import pytest
from pydantic import ValidationError

from bookalpha.agents import graph
from bookalpha.backtest import runner as qlib
from bookalpha.config import load_base_config
from bookalpha.data import loader
from bookalpha.diagnostics import engine
from bookalpha.rag import tools
from bookalpha.sandbox import runner
from bookalpha.schemas import AVAILABLE_FIELDS, RetrievalResult, SplitMode
from bookalpha.testing import backtest, demo, factors, market, rag


@pytest.mark.parametrize(
    ("real", "mock"),
    [
        (loader.load_market_data, market.load_market_data),
        (loader.compute_forward_returns, market.compute_forward_returns),
        (loader.load_forward_returns, market.load_forward_returns),
        (loader.load_alpha158, market.load_alpha158),
        (tools.search_alpha_ideas, rag.search_alpha_ideas),
        (tools.search_remediation, rag.search_remediation),
        (tools.get_chapter_context, rag.get_chapter_context),
        (runner.execute_factor_in_sandbox, factors.execute_factor_in_sandbox),
        (engine.FactorEvaluator, factors.FactorEvaluator),
        (engine.FactorEvaluator.evaluate, factors.FactorEvaluator.evaluate),
        (engine.diagnose_factor, factors.diagnose_factor),
        (graph.run_evolution_loop, demo.run_evolution_loop),
        (qlib.run_qlib_backtest, backtest.run_qlib_backtest),
    ],
)
def test_mock_signatures(real, mock):
    assert signature(real) == signature(mock)


@pytest.mark.parametrize("split", [SplitMode.TRAIN, SplitMode.VALID])
def test_synthetic_panel_and_horizon_boundaries(split):
    config = load_base_config("configs/base.yaml")
    df = market.load_market_data(config, mode=split)
    assert tuple(df.columns) == AVAILABLE_FIELDS
    assert df.index.names == ["datetime", "instrument"]
    assert df.index.is_unique and df.index.is_monotonic_increasing
    assert df.index.get_level_values("datetime").max().date() < config.splits.test.start_date
    alpha = market.load_alpha158(config, mode=split)
    assert alpha.shape == (len(df), 158) and alpha.columns.is_unique
    assert alpha.equals(market.load_alpha158(config).loc[df.index])
    labels = market.compute_forward_returns(df)
    combined = market.compute_forward_returns(market.load_market_data(config))
    assert list(labels) == config.labels.diagnostic_horizons
    for h, series in labels.items():
        assert combined[h].loc[df.index].equals(series)
        assert series.index.equals(df.index)
        for instrument, group in df.groupby(level="instrument"):
            values = series.xs(instrument, level="instrument")
            assert values.iloc[0] == pytest.approx(group.open.iloc[h + 1] / group.open.iloc[1] - 1)
            assert values.tail(h + 1).isna().all()
            assert values.iloc[-h - 2] == pytest.approx(
                group.open.iloc[-1] / group.open.iloc[-h - 1] - 1
            )
    cutoff = df.index.get_level_values("datetime").unique()[-3].date()
    masked = market.compute_forward_returns(df, valid_end_date=cutoff)
    assert masked[5].groupby(level="instrument").tail(8).isna().all()


@pytest.mark.parametrize("load", [market.load_alpha158, market.load_market_data])
def test_no_test_data(load):
    with pytest.raises(ValueError, match="Test"):
        load(load_base_config("configs/base.yaml"), mode=SplitMode.TEST)


def test_tool_views_and_routing():
    (card,) = rag.search_alpha_ideas("reversal")
    assert card.text is None and card.is_card
    assert not rag.search_alpha_ideas("reversal", exclude_chapters=[card.chapter])
    assert not rag.search_alpha_ideas("reversal", include_proxyable=False)
    (raw,) = rag.search_alpha_ideas("reversal", view="raw_chunk")
    assert raw.text and raw.text == rag.get_chapter_context(card.chunk_id).center_chunk.text
    hidden = rag.get_chapter_context(card.chunk_id, include_raw_formula=False)
    assert hidden.center_chunk.text == card.mechanism_summary
    assert rag.search_remediation(["COST_EROSION"], "cost")
    assert not rag.search_remediation(["REGIME_SENSITIVE"], "cost")
    for data in ({**card.model_dump(), "text": raw.text}, {**raw.model_dump(), "text": None}):
        with pytest.raises(ValidationError):
            RetrievalResult.model_validate(data)


def test_sandbox_refuses_unknown_code_and_diagnosis_checks_index():
    from bookalpha.config import load_experiment_config

    config = load_experiment_config("configs/ablations/full.yaml")
    df = market.load_market_data(config.base, mode=SplitMode.VALID)
    signal, failed = factors.execute_factor_in_sandbox("raise RuntimeError()", df)
    assert signal is None and not failed.passed
    signal, passed = factors.execute_factor_in_sandbox(factors.SPREAD, df)
    assert passed.passed
    with pytest.raises(ValueError, match="Misaligned"):
        factors.diagnose_factor(signal.iloc[1:], df, market.compute_forward_returns(df), config)
