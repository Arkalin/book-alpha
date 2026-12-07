"""Verify validation, persistence, and import isolation of the shared schemas."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from inspect import signature
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel, ValidationError

from bookalpha.schemas import (
    AUXILIARY_FIELDS,
    AVAILABLE_FIELDS,
    AgentDecision,
    BacktestSummary,
    ChapterContext,
    ChapterCoverage,
    ChapterCoverageEntry,
    ChunkMetadata,
    ComputeFactorFn,
    CreativeExtension,
    CriticDecision,
    CriticReview,
    DecaySymptom,
    DerivationType,
    DiagnosisReport,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    FactorFamily,
    HypothesisSpec,
    KnowledgeCard,
    LibraryType,
    NodeStatus,
    PeriodMetrics,
    RejectReasonCategory,
    RetrievalResult,
    RevisionExtension,
    RevisionPlan,
    RobustnessMetrics,
    RoleUsage,
    SandboxReport,
    SplitMode,
    SynthesisMode,
    Transferability,
    UsageSummary,
)

ModelT = TypeVar("ModelT", bound=BaseModel)


def _round_trip(model: ModelT) -> ModelT:
    restored = type(model).model_validate_json(model.model_dump_json())
    assert restored == model
    return restored


def test_chunk_metadata_round_trip(sample_chunk_metadata: ChunkMetadata) -> None:
    restored = _round_trip(sample_chunk_metadata)

    assert restored.library_type is LibraryType.ALPHA_IDEA
    assert restored.factor_family is FactorFamily.REVERSAL
    assert restored.transferability is Transferability.PROXYABLE
    assert restored.decay_symptoms[0] is DecaySymptom.FAST_HORIZON_DECAY


def test_knowledge_card_round_trip(sample_chunk_metadata: ChunkMetadata) -> None:
    card = KnowledgeCard.model_validate(
        {
            **sample_chunk_metadata.model_dump(exclude={"is_card", "text"}),
            "applicable_regimes": ["high liquidity"],
            "failure_modes": ["persistent trend"],
        }
    )
    restored = _round_trip(card)

    assert restored.chunk_id == sample_chunk_metadata.chunk_id
    assert restored.mechanism_summary == sample_chunk_metadata.mechanism_summary
    assert restored.text is None
    assert restored.is_card is True


def test_retrieval_result_round_trip(sample_chunk_metadata: ChunkMetadata) -> None:
    source = sample_chunk_metadata
    result = RetrievalResult(
        chunk_id=source.chunk_id,
        library_type=source.library_type,
        book=source.book,
        chapter=source.chapter,
        page=source.page,
        citation=source.citation,
        score=0.82,
        transferability=source.transferability,
        factor_family=source.factor_family,
        mechanism_summary=source.mechanism_summary,
        proxy_hints=source.proxy_hints,
        decay_symptoms=source.decay_symptoms,
        metadata={"rank": 1, "retrievers": ["dense", "sparse"]},
    )
    restored = _round_trip(result)

    assert restored.view == "mechanism_card"
    assert restored.text is None
    raw_result = RetrievalResult.model_validate(
        {**result.model_dump(), "view": "raw_chunk", "text": source.text}
    )
    assert _round_trip(raw_result).text == source.text


def test_chapter_context_round_trip(sample_chunk_metadata: ChunkMetadata) -> None:
    chunk = sample_chunk_metadata
    context = ChapterContext(
        chunk_id=chunk.chunk_id,
        book=chunk.book,
        chapter=chunk.chapter,
        page=chunk.page,
        center_chunk=chunk,
        previous_chunks=[chunk.model_copy(update={"chunk_id": "previous", "page": 83})],
        next_chunks=[chunk.model_copy(update={"chunk_id": "next", "page": 85})],
    )
    restored = _round_trip(context)

    assert restored.include_raw_formula is True
    assert restored.center_chunk.text == chunk.text
    assert restored.previous_chunks[0].page == 83
    assert restored.next_chunks[0].page == 85


def test_sandbox_report_round_trip(sample_sandbox_report: SandboxReport) -> None:
    restored = _round_trip(sample_sandbox_report)

    assert restored.ast_metrics is not None
    assert restored.ast_metrics.constant_only_change is True
    assert restored.ast_metrics.edit_distance == 1
    assert restored.dynamic_check is not None
    assert restored.dynamic_check.truncation_passed is False
    assert restored.dynamic_check.first_divergent_date == "2023-08-17"
    assert restored.health_check is not None
    assert restored.health_check.coverage == 0.98


def test_diagnosis_report_round_trip(sample_diagnosis_report: DiagnosisReport) -> None:
    payload = sample_diagnosis_report.model_dump_json()
    document = json.loads(payload)
    dimensions = {"temporal", "horizon", "regime", "style", "turnover_cost", "distribution"}
    for split in ("train", "valid"):
        assert dimensions <= document[split].keys()
        assert set(document[split]["horizon"]["horizon_rank_ic"]) == {"1", "5", "20"}

    restored = DiagnosisReport.model_validate_json(payload)

    assert restored == sample_diagnosis_report
    assert restored.split_mode is SplitMode.EVOLUTION
    assert restored.decay_symptoms[0] is DecaySymptom.FAST_HORIZON_DECAY
    assert restored.train.horizon.horizon_rank_ic[20] == 0.011
    assert restored.valid.horizon.horizon_rank_ic[20] == 0.003
    assert restored.train.style.resid_rank_ic == 0.025
    assert restored.valid.style.resid_rank_ic == 0.014
    assert restored.temporal_comparison.ic_retention_ratio == 0.6
    assert restored.gate.reasons


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_diagnosis_report_rejects_non_finite_metrics(
    sample_diagnosis_report: DiagnosisReport, value: float
) -> None:
    data = sample_diagnosis_report.model_dump()
    data["valid"]["horizon"]["horizon_rank_icir"][5] = value
    data["valid"]["turnover_cost"]["net_sharpe"] = value
    with pytest.raises(ValidationError) as error:
        DiagnosisReport.model_validate(data)

    assert {(item["loc"], item["type"]) for item in error.value.errors()} == {
        (("valid", "horizon", "horizon_rank_icir", 5), "finite_number"),
        (("valid", "turnover_cost", "net_sharpe"), "finite_number"),
    }


def test_first_principles_hypothesis_round_trip(creative_extension: CreativeExtension) -> None:
    hypothesis = HypothesisSpec(
        name="Price-pressure reversal",
        factor_family=FactorFamily.REVERSAL,
        derivation_type=DerivationType.FIRST_PRINCIPLES,
        source_claim=[],
        creative_extension=creative_extension,
    )
    restored = _round_trip(hypothesis)

    assert restored.source_claim == []
    assert restored.derivation_type is DerivationType.FIRST_PRINCIPLES
    with pytest.raises(ValidationError, match="creative_extension"):
        HypothesisSpec.model_validate(hypothesis.model_dump(exclude={"creative_extension"}))


@pytest.mark.parametrize(
    "derivation_type",
    [
        DerivationType.REPLICATION,
        DerivationType.PROXY_ADAPTATION,
        DerivationType.CROSS_SYNTHESIS,
        DerivationType.STRUCTURAL_TWIST,
    ],
)
def test_sourced_hypothesis_requires_claim(
    derivation_type: DerivationType, creative_extension: CreativeExtension
) -> None:
    with pytest.raises(ValidationError, match="source_claim must be non-empty"):
        HypothesisSpec(
            name="Price-pressure reversal",
            factor_family=FactorFamily.REVERSAL,
            derivation_type=derivation_type,
            source_claim=[],
            creative_extension=creative_extension,
        )


def test_sourced_hypothesis_round_trip(
    sample_evolution_node: EvolutionNode, creative_extension: CreativeExtension
) -> None:
    hypothesis = HypothesisSpec(
        name="Adapted price-pressure reversal",
        factor_family=FactorFamily.REVERSAL,
        derivation_type=DerivationType.PROXY_ADAPTATION,
        source_claim=sample_evolution_node.source_claim,
        creative_extension=creative_extension,
    )

    assert _round_trip(hypothesis).source_claim[0].page == 84


def test_critic_review_round_trip() -> None:
    review = CriticReview(
        decision=CriticDecision.REJECT,
        reject_reason_category=RejectReasonCategory.WEAK_PROXY,
        grounding_feedback="The source description is accurate.",
        extension_feedback="The chosen proxy does not capture price pressure.",
        actionable_suggestions=["Explain the link to intraday liquidity."],
    )

    assert _round_trip(review).reject_reason_category is RejectReasonCategory.WEAK_PROXY


def test_revision_plan_allows_empty_source_claim() -> None:
    plan = RevisionPlan(
        decision=AgentDecision.REFINE,
        base_node_id="node-1",
        attribution_summary="Excess turnover erodes net returns.",
        derivation_type=DerivationType.STRUCTURAL_TWIST,
        source_claim=[],
        creative_extension=RevisionExtension(
            target_symptoms=[DecaySymptom.COST_EROSION],
            structural_changes="Gate rebalancing on trading liquidity.",
            formula_latex=r"s_t \cdot \mathbf{1}_{v_t > v_{\min}}",
        ),
    )
    restored = _round_trip(plan)

    assert restored.source_claim == []
    assert restored.derivation_type is DerivationType.STRUCTURAL_TWIST


@pytest.mark.parametrize("with_null", [False, True])
def test_refine_requires_creative_extension(with_null: bool) -> None:
    data = {
        "decision": "REFINE",
        "base_node_id": "node-1",
        "attribution_summary": "Excess turnover erodes net returns.",
        "derivation_type": "structural_twist",
    }
    if with_null:
        data["creative_extension"] = None
    with pytest.raises(ValidationError, match="creative_extension is required"):
        RevisionPlan.model_validate(data)


def test_revision_plan_rejects_replication() -> None:
    with pytest.raises(ValidationError, match="derivation_type"):
        RevisionPlan.model_validate(
            {
                "decision": "REFINE",
                "base_node_id": "node-1",
                "attribution_summary": "Excess turnover erodes net returns.",
                "derivation_type": "replication",
                "creative_extension": {
                    "structural_changes": "Gate rebalancing on trading liquidity.",
                    "formula_latex": "s_t",
                },
            }
        )


@pytest.mark.parametrize("decision", [AgentDecision.ACCEPT, AgentDecision.ABANDON])
def test_terminal_decisions_do_not_require_refinement(decision: AgentDecision) -> None:
    plan = RevisionPlan(
        decision=decision,
        base_node_id="node-1",
        attribution_summary="No further refinement needed.",
        derivation_type=DerivationType.FIRST_PRINCIPLES,
    )
    assert _round_trip(plan).creative_extension is None


def test_reverted_evolution_node_jsonl_round_trip(
    sample_evolution_node: EvolutionNode, tmp_path: Path
) -> None:
    path = tmp_path / "evolution_tree.jsonl"
    path.write_text(sample_evolution_node.model_dump_json() + "\n", encoding="utf-8")
    [line] = path.read_text(encoding="utf-8").splitlines()
    restored = EvolutionNode.model_validate_json(line)

    assert restored == sample_evolution_node
    assert restored.status is NodeStatus.REVERTED
    assert restored.action is AgentDecision.REFINE
    assert (restored.node_id, restored.seed_id) == ("node-3", "seed-1")
    assert (restored.parent_id, restored.base_node_id, restored.reverted_from) == (
        "node-2",
        "node-1",
        "node-2",
    )
    assert isinstance(restored.creative_extension, RevisionExtension)


def test_seed_node_creative_extension_round_trip(creative_extension: CreativeExtension) -> None:
    node = EvolutionNode(
        node_id="node-1",
        seed_id="seed-1",
        derivation_type=DerivationType.FIRST_PRINCIPLES,
        creative_extension=creative_extension,
    )

    assert isinstance(_round_trip(node).creative_extension, CreativeExtension)


def test_experience_entry_round_trip() -> None:
    entry = ExperienceEntry(
        entry_id="experience-1",
        exp_id="run-1",
        node_id="node-3",
        factor_family=FactorFamily.REVERSAL,
        decay_symptoms=[DecaySymptom.COST_EROSION],
        revision_type="smoothing",
        derivation_type=DerivationType.STRUCTURAL_TWIST,
        delta_fitness=-0.03,
        outcome=NodeStatus.REVERTED,
        lesson="Smoothing alone did not recover net returns.",
        created_at=datetime(2025, 1, 2, tzinfo=timezone.utc),
    )

    assert _round_trip(entry).outcome is NodeStatus.REVERTED


def test_chapter_coverage_round_trip() -> None:
    coverage = ChapterCoverage(
        exp_id="run-1",
        entries=[
            ChapterCoverageEntry(
                library_type=LibraryType.REMEDIATION,
                book="Active Portfolio Management",
                chapter="Transaction Costs",
                explored_count=4,
                accepted_count=1,
                acceptance_rate=0.25,
            )
        ],
        updated_at=datetime(2025, 1, 2, tzinfo=timezone.utc),
    )

    assert _round_trip(coverage).entries[0].library_type is LibraryType.REMEDIATION


def test_event_record_round_trip() -> None:
    event = EventRecord(
        event_id="event-1",
        exp_id="run-1",
        timestamp=datetime(2025, 1, 2, 3, 4, tzinfo=timezone.utc),
        stage="diagnosing",
        event_type="gate_evaluated",
        seed_id="seed-1",
        node_id="node-3",
        role="diagnostician",
        message="Gate evaluation finished.",
        payload={"gate": {"passed": False, "reasons": ["High redundancy"]}},
    )

    assert _round_trip(event).timestamp.utcoffset() == event.timestamp.utcoffset()


def test_usage_summary_round_trip() -> None:
    usage = UsageSummary(
        exp_id="run-1",
        roles={
            "critic": RoleUsage(
                role="critic",
                model="test-model",
                requests=3,
                retries=1,
                input_tokens=600,
                output_tokens=120,
                estimated_cost_usd=0.006,
            )
        },
        total_requests=3,
        total_retries=1,
        total_input_tokens=600,
        total_output_tokens=120,
        total_estimated_cost_usd=0.006,
    )

    assert isinstance(_round_trip(usage).roles["critic"], RoleUsage)


def test_backtest_summary_round_trip() -> None:
    summary = BacktestSummary(
        exp_id="run-1",
        universe="CSI300",
        synthesis_mode=SynthesisMode.ALPHA158_INCREMENTAL,
        train=PeriodMetrics(rank_ic=0.03, rank_icir=0.33),
        valid=PeriodMetrics(rank_ic=0.022, rank_icir=0.23),
        test=PeriodMetrics(annual_return=0.11, sharpe=0.82, max_drawdown=-0.12),
        robustness=RobustnessMetrics(
            total_evaluated=50,
            accepted_count=4,
            acceptance_rate=0.08,
            rejected_count=12,
            reverted_count=20,
            abandoned_count=14,
            bh_fdr_significant_ratio=0.06,
            deflated_sharpe_ratio=0.8,
            subperiod_metrics={"2024-09": PeriodMetrics(sharpe=0.91)},
        ),
        factor_ids=["close_vwap_reversal"],
        feature_importance={"close_vwap_reversal": 0.12},
        metadata={"benchmark": "CSI300"},
    )
    restored = _round_trip(summary)

    assert restored.synthesis_mode is SynthesisMode.ALPHA158_INCREMENTAL
    assert restored.robustness is not None
    assert isinstance(restored.robustness.subperiod_metrics["2024-09"], PeriodMetrics)


@pytest.mark.parametrize(
    ("field", "value", "error_location"),
    [
        ("decay_symptoms", ["UNRECOGNIZED_SYMPTOM"], ("decay_symptoms", 0)),
        ("transferability", "unsupported", ("transferability",)),
        ("factor_family", "unsupported", ("factor_family",)),
        ("library_type", "unsupported", ("library_type",)),
    ],
)
def test_invalid_enums_are_rejected(
    sample_chunk_metadata: ChunkMetadata,
    field: str,
    value: object,
    error_location: tuple[str | int, ...],
) -> None:
    payload = {**sample_chunk_metadata.model_dump(mode="json"), field: value}
    with pytest.raises(ValidationError) as exc:
        ChunkMetadata.model_validate_json(json.dumps(payload))

    [error] = exc.value.errors()
    assert error["loc"] == error_location
    assert error["type"] == "enum"


def test_chunk_metadata_rejects_unknown_fields(sample_chunk_metadata: ChunkMetadata) -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ChunkMetadata.model_validate({**sample_chunk_metadata.model_dump(), "typo": True})


def test_available_fields_exclude_backtest_auxiliary_fields() -> None:
    assert isinstance(AVAILABLE_FIELDS, tuple)
    assert len(AVAILABLE_FIELDS) == 13
    assert AVAILABLE_FIELDS == (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "vwap",
        "amount",
        "turnover",
        "market_cap",
        "industry",
        "is_limit_up",
        "is_limit_down",
        "is_suspended",
    )
    assert AUXILIARY_FIELDS == (
        "is_st",
        "next_open_limit_up",
        "next_open_limit_down",
        "next_open_suspended",
    )
    assert set(AVAILABLE_FIELDS).isdisjoint(AUXILIARY_FIELDS)


def test_decay_symptom_values() -> None:
    assert len(DecaySymptom.__members__) == 15
    assert {symptom.value for symptom in DecaySymptom} == {
        "OVERFIT_DROP",
        "SIGN_FLIP",
        "TEMPORAL_DECAY",
        "FAST_HORIZON_DECAY",
        "TOO_SLOW_LAG",
        "REGIME_SENSITIVE",
        "HIGH_VOL_CRASH",
        "STYLE_BETA_DRIFT",
        "INDUSTRY_CONCENTRATION",
        "COST_EROSION",
        "ILLIQUID_LIMIT_TRAP",
        "OUTLIER_NONLINEAR",
        "SHORT_SIDE_ONLY",
        "NON_MONOTONIC",
        "HIGH_REDUNDANCY",
    }
    assert all(symptom.value == symptom.name for symptom in DecaySymptom)


def test_schema_import_does_not_load_domain_or_heavy_dependencies(repo_root: Path) -> None:
    script = """
import sys
import bookalpha.schemas

forbidden = {
    "numpy", "pandas", "scipy", "yaml", "pyqlib", "faiss", "langgraph", "fastapi",
    "bookalpha.config", "bookalpha.data", "bookalpha.rag", "bookalpha.sandbox",
    "bookalpha.diagnostics", "bookalpha.agents", "bookalpha.backtest", "bookalpha.utils",
}
loaded = {name for name in sys.modules if any(
    name == prefix or name.startswith(prefix + ".") for prefix in forbidden
)}
assert not loaded, f"Unexpected imports: {sorted(loaded)}"
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=repo_root,
        env={**os.environ, "PYTHONPATH": str(repo_root / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_compute_factor_protocol() -> None:
    def compute_factor(df: object) -> object:
        return df

    assert isinstance(compute_factor, ComputeFactorFn)
    assert not isinstance(object(), ComputeFactorFn)
    call_signature = signature(ComputeFactorFn.__call__)
    assert list(call_signature.parameters) == ["self", "df"]
    assert call_signature.parameters["df"].annotation == "pd.DataFrame"
    assert call_signature.return_annotation == "pd.Series"
