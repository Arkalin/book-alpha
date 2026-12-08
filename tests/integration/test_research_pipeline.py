"""Exercise the production research path without model calls or a Test provider."""

from unittest.mock import Mock

import pytest
from tests.data.sample import make_sample

from bookalpha.agents.graph import run_evolution_loop
from bookalpha.agents.memory import load_evolution_tree, load_manifest
from bookalpha.config import load_experiment_config
from bookalpha.data.prepare import build_providers
from bookalpha.schemas import CriticReview, HypothesisSpec
from bookalpha.utils import llm


def test_no_rag_evolution_on_a_real_qlib_provider(tmp_path, monkeypatch):
    pytest.importorskip("qlib")
    pytest.importorskip("langgraph.graph")
    cfg = make_sample(load_experiment_config("configs/ablations/no_rag.yaml"), tmp_path)
    cfg.evolution.budget = 1
    provider = build_providers(cfg.base, include_test=False)
    assert not (provider / "holdout").exists()

    proposal = HypothesisSpec.model_validate(
        {
            "name": "intraday spread",
            "factor_family": "reversal",
            "derivation_type": "first_principles",
            "creative_extension": {
                "delta_from_source": "Independent proposal",
                "economic_mechanism": "Temporary intraday price pressure",
                "formula_latex": "close - vwap",
            },
        }
    )
    review = CriticReview.model_validate(
        {
            "decision": "APPROVE",
            "reject_reason_category": "none",
            "grounding_feedback": "No source claimed",
            "extension_feedback": "Causal price inputs only",
        }
    )
    clients = {role: Mock() for role in ("researcher", "critic", "coder")}
    clients["researcher"].complete_structured.return_value = proposal
    clients["critic"].complete_structured.return_value = review
    clients[
        "coder"
    ].complete_text.return_value = "def compute_factor(df):\n    return df.close - df.vwap"
    monkeypatch.setattr(llm, "create_llm_client", lambda _, *, role, **kwargs: clients[role])
    run = run_evolution_loop(cfg, exp_id="integration")
    manifest = load_manifest(run)
    assert (manifest.status, manifest.evaluated) == ("completed", 1)
    (node,) = load_evolution_tree(run)
    assert node.sandbox_report.passed
    assert node.diagnosis.valid.turnover_cost.tradable_rank_ic is not None
    assert "CSI300 closes" in node.diagnosis.summary
