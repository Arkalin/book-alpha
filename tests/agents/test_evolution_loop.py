"""Exercise the experiment driver with offline data and scripted role responses."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from itertools import repeat
from pathlib import Path
from typing import Literal, cast
from unittest.mock import Mock, create_autospec

import pandas as pd
import pytest
import yaml
from pandas.testing import assert_series_equal

from bookalpha.agents import graph, memory
from bookalpha.agents.state import (
    format_node_id,
    format_seed_id,
    schedule_exploration_mode_for_seed,
)
from bookalpha.config import ExperimentConfig, LLMConfig, load_experiment_config
from bookalpha.data import loader
from bookalpha.diagnostics import engine
from bookalpha.rag.index import RUN_INDEX_VERSION_FILE, IndexLayout, load_run_index_version
from bookalpha.rag.retriever import HybridRetriever
from bookalpha.sandbox import runner
from bookalpha.schemas import (
    AgentDecision,
    ChapterContext,
    ChapterCoverage,
    CreativeExtension,
    CriticDecision,
    CriticReview,
    DerivationType,
    DiagnosisReport,
    EventRecord,
    FactorFamily,
    HypothesisSpec,
    NodePayload,
    NodeStatus,
    RejectReasonCategory,
    RetrievalResult,
    RevisionExtension,
    RevisionPlan,
    RunManifest,
    RunPayload,
    SandboxReport,
    SourceClaim,
    SplitMode,
    UsageSummary,
)
from bookalpha.testing import factors, market, rag
from bookalpha.utils import llm
from bookalpha.utils.diff import compute_code_diff
from bookalpha.utils.usage import load_usage_summary

pytest.importorskip("langgraph.graph")

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("researcher", "critic", "coder", "diagnostician")
EXP_ID = "experiment"
OLD_INDEX_VERSION = "1" * 32
NEW_INDEX_VERSION = "2" * 32
Reply = HypothesisSpec | CriticReview | RevisionPlan | str | BaseException
Evaluation = tuple[float, bool, Literal[1, -1]]


def _claim(index: int) -> SourceClaim:
    chunk = rag.chunks()[index]
    return SourceClaim(
        chunk_id=chunk.chunk_id,
        book=chunk.book,
        chapter=chunk.chapter,
        page=chunk.page,
        summary=chunk.mechanism_summary,
    )


def _second_idea_context() -> ChapterContext:
    source = rag.get_chapter_context("idea-1")
    chunk = source.center_chunk.model_copy(
        update={
            "chunk_id": "idea-2",
            "book": "Other Synthetic Notes",
            "citation": "Other Synthetic Notes, p. 1",
            "factor_family": FactorFamily.MOMENTUM,
        }
    )
    return source.model_copy(
        update={"chunk_id": chunk.chunk_id, "book": chunk.book, "center_chunk": chunk}
    )


def _hypothesis() -> HypothesisSpec:
    return HypothesisSpec(
        name="price_pressure",
        factor_family=FactorFamily.REVERSAL,
        derivation_type=DerivationType.PROXY_ADAPTATION,
        source_claim=[_claim(0)],
        creative_extension=CreativeExtension(
            delta_from_source="Use closing prices to proxy temporary order imbalance.",
            economic_mechanism="Temporary price pressure reverses.",
            formula_latex="close - vwap",
        ),
    )


def _revision() -> RevisionPlan:
    return RevisionPlan(
        decision=AgentDecision.REFINE,
        base_node_id="suggested-by-llm",
        attribution_summary="Normalize price pressure by the opening price.",
        derivation_type=DerivationType.STRUCTURAL_TWIST,
        source_claim=[_claim(1)],
        creative_extension=RevisionExtension(
            structural_changes="Normalize the spread by price.",
            formula_latex="(close - vwap) / open",
        ),
    )


def _review(decision: CriticDecision) -> CriticReview:
    return CriticReview(
        decision=decision,
        reject_reason_category=(
            RejectReasonCategory.NONE
            if decision == CriticDecision.APPROVE
            else RejectReasonCategory.LOGIC_FLAW
        ),
        grounding_feedback="The source supports temporary price pressure.",
        extension_feedback="Check the economic mechanism.",
    )


@dataclass
class OfflineRun:
    runs_dir: Path
    clients: dict[str, Mock]
    market_loader: Mock
    alpha_loader: Mock
    labeler: Mock
    sandbox: Mock
    idea_search: Mock
    remediation_search: Mock
    chapter_lookup: Mock
    client_factory: Mock
    evaluator_factory: Mock
    replies: dict[str, Iterator[Reply]] = field(default_factory=dict)
    scores: Iterator[Evaluation] | None = None
    reports: list[DiagnosisReport] = field(default_factory=list)
    pools: list[dict[str, pd.Series]] = field(default_factory=list)

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / EXP_ID

    def config(self, ablation: str = "full", *, budget: int = 2) -> ExperimentConfig:
        return load_experiment_config(
            ROOT / "configs" / "ablations" / f"{ablation}.yaml",
            {
                "base.paths.runs_dir": str(self.runs_dir),
                "evolution.budget": budget,
                "rag.libraries.alpha_idea_index_dir": str(self.runs_dir.parent / "ideas"),
                "rag.libraries.remediation_index_dir": str(self.runs_dir.parent / "remediation"),
            },
        )

    def script(
        self,
        *,
        codes: Sequence[str | BaseException] = (),
        reviews: Sequence[CriticDecision] | None = None,
        revisions: Sequence[RevisionPlan | BaseException] = (),
        scores: Sequence[Evaluation] | None = None,
    ) -> None:
        self.replies.update(
            researcher=repeat(_hypothesis()),
            critic=(
                repeat(_review(CriticDecision.APPROVE))
                if reviews is None
                else (_review(decision) for decision in reviews)
            ),
            coder=iter(codes),
            diagnostician=iter(revisions),
        )
        self.scores = iter(scores) if scores is not None else None

    def role_calls(self, role: str) -> Mock:
        client = self.clients[role]
        return cast(Mock, client.complete_text if role == "coder" else client.complete_structured)


def _publish_offline_index(config: ExperimentConfig, version: str) -> IndexLayout:
    layout = IndexLayout(config.rag)
    # The role tools are injected below; only the publication layout is needed.
    for path in layout.archives(version).values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    layout.pointer.write_text(version, encoding="ascii")
    return layout


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OfflineRun:
    context = _second_idea_context()

    def search_ideas(*args, **kwargs) -> list[RetrievalResult]:
        results = rag.search_alpha_ideas(*args, **kwargs)
        return [
            *results,
            *[
                card.model_copy(
                    update={
                        "chunk_id": context.chunk_id,
                        "book": context.book,
                        "citation": context.center_chunk.citation,
                        "factor_family": context.center_chunk.factor_family,
                    }
                )
                for card in results
            ],
        ]

    def lookup(chunk_id: str, **kwargs) -> ChapterContext:
        if chunk_id == context.chunk_id:
            return context
        return rag.get_chapter_context(chunk_id, **kwargs)

    def client_factory(
        config: LLMConfig, *, role: str, on_usage: llm.UsageCallback | None = None
    ) -> llm.RoleLLMClient:
        def complete(*, tools: Sequence[llm.ToolSpec], **kwargs: object) -> Reply:
            for tool in tools:
                arguments = {"query": "price pressure"}
                if tool.name == "search_remediation":
                    tool.handler({**arguments, "symptoms": ["HIGH_REDUNDANCY"]})
                else:
                    assert tool.name == "search_alpha_ideas"
                    tool.handler(arguments)
            reply = next(run.replies[role])
            if role == "researcher" and isinstance(reply, HypothesisSpec):
                mode = json.JSONDecoder().raw_decode(cast(str, kwargs["user_prompt"]))[0][
                    "exploration_mode"
                ]
                if mode == "cross_synthesis":
                    second = SourceClaim(
                        chunk_id=context.chunk_id,
                        book=context.book,
                        page=context.page,
                        chapter=context.chapter,
                        summary=context.center_chunk.mechanism_summary,
                    )
                    reply = reply.model_copy(
                        update={
                            "derivation_type": DerivationType.CROSS_SYNTHESIS,
                            "source_claim": [*reply.source_claim, second],
                        }
                    )
            assert on_usage is not None
            retries = (
                getattr(config.roles, role).max_retries
                if isinstance(reply, llm.LLMInvocationError)
                else 0
            )
            on_usage(role=role, model="offline", input_tokens=7, output_tokens=3, retries=retries)
            if isinstance(reply, BaseException):
                raise reply
            return reply

        run.role_calls(role).side_effect = complete
        return cast(llm.RoleLLMClient, run.clients[role])

    class ScriptedEvaluator(factors.FactorEvaluator):
        def evaluate(
            self,
            factor: pd.Series,
            df: pd.DataFrame,
            labels: Mapping[int, pd.Series],
            *,
            factor_id: str | None = None,
            pool_factors: Mapping[str, pd.Series] | None = None,
            alpha158_factors: Mapping[str, pd.Series] | None = None,
            sandbox_report: SandboxReport | None = None,
        ) -> DiagnosisReport:
            run.pools.append(dict(pool_factors or {}))
            assert alpha158_factors is not None and len(alpha158_factors) == 158
            report = super().evaluate(
                factor,
                df,
                labels,
                factor_id=factor_id,
                pool_factors=pool_factors,
                alpha158_factors=alpha158_factors,
                sandbox_report=sandbox_report,
            )
            if run.scores is not None:
                score, passed, sign = next(run.scores)
                report.fitness.total_score = score
                report.gate.passed = passed
                report.gate.reasons = [] if passed else ["Scripted fine-grained gate reason"]
                report.signal_sign = sign
                report.sign_flipped = sign == -1
            run.reports.append(report)
            return report

    run = OfflineRun(
        runs_dir=tmp_path / "runs",
        clients={
            role: create_autospec(llm.RoleLLMClient, instance=True, spec_set=True) for role in ROLES
        },
        market_loader=Mock(wraps=market.load_market_data),
        alpha_loader=Mock(wraps=market.load_alpha158),
        labeler=Mock(wraps=market.load_forward_returns),
        sandbox=Mock(wraps=factors.execute_factor_in_sandbox),
        idea_search=Mock(wraps=search_ideas),
        remediation_search=Mock(wraps=rag.search_remediation),
        chapter_lookup=Mock(wraps=lookup),
        client_factory=Mock(side_effect=client_factory),
        evaluator_factory=Mock(side_effect=ScriptedEvaluator),
    )
    monkeypatch.setattr(loader, "load_market_data", run.market_loader)
    monkeypatch.setattr(loader, "load_diagnostic_context", lambda _, df: df.iloc[:, :0])
    monkeypatch.setattr(loader, "load_alpha158", run.alpha_loader)
    monkeypatch.setattr(loader, "load_forward_returns", run.labeler)
    monkeypatch.setattr(runner, "execute_factor_in_sandbox", run.sandbox)
    monkeypatch.setattr(engine, "FactorEvaluator", run.evaluator_factory)
    monkeypatch.setattr(HybridRetriever, "search_alpha_ideas", run.idea_search)
    monkeypatch.setattr(HybridRetriever, "search_remediation", run.remediation_search)
    monkeypatch.setattr(HybridRetriever, "get_chapter_context", run.chapter_lookup)
    monkeypatch.setattr(llm, "create_llm_client", run.client_factory)
    _publish_offline_index(run.config(), OLD_INDEX_VERSION)
    return run


def _terminal_checkpoint(run_dir: Path, status: str, *, evaluated: int) -> RunManifest:
    manifest = memory.load_manifest(run_dir)
    assert manifest.status == status
    assert manifest.evaluated == evaluated
    assert manifest.is_mock is False
    events = memory.load_events(run_dir)
    assert [event.stage for event in events if event.event_type == "run_status"] == [
        "start",
        "finish",
    ]
    assert events[0].payload == RunPayload(status="running", budget=manifest.budget, evaluated=0)
    finish = events[-1]
    assert finish.stage == "finish" and manifest.last_event_id == finish.event_id
    assert isinstance(finish.payload, RunPayload)
    assert (finish.payload.status, finish.payload.budget, finish.payload.evaluated) == (
        status,
        manifest.budget,
        evaluated,
    )
    return manifest


@pytest.mark.parametrize("ablation", ["full", "no_rag", "no_diagnosis"])
def test_evolution_ablations(
    offline: OfflineRun, monkeypatch: pytest.MonkeyPatch, ablation: str
) -> None:
    config = offline.config(ablation, budget=4)
    key_env = config.llm.provider.api_key_env
    monkeypatch.setenv(key_env, "private-offline-test-key")
    offline.script(
        codes=[factors.SCALED, factors.SPREAD, factors.SCALED, factors.SCALED],
        revisions=[_revision(), _revision()],
        scores=[(0.14, True, -1), (0.11, False, 1), (0.04, False, 1), (0.15, True, 1)],
    )

    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)

    assert run_dir == offline.run_dir
    manifest = _terminal_checkpoint(run_dir, "completed", evaluated=4)
    assert manifest.exp_id == EXP_ID and manifest.ablation_name == ablation
    assert manifest.budget == 4 and manifest.resume_from_node_id is None
    snapshot = (run_dir / "config_snapshot.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(snapshot) == config.model_dump(mode="json")
    assert key_env in snapshot and "private-offline-test-key" not in snapshot

    offline.market_loader.assert_called_once_with(
        config.base, universe=None, mode=SplitMode.EVOLUTION
    )
    offline.alpha_loader.assert_called_once_with(
        config.base, universe=None, mode=SplitMode.EVOLUTION
    )
    offline.evaluator_factory.assert_called_once_with(config, mode=SplitMode.EVOLUTION)
    offline.labeler.assert_called_once_with(
        config.base,
        mode=SplitMode.EVOLUTION,
        horizons=config.base.labels.diagnostic_horizons,
        market=offline.sandbox.call_args.args[1],
    )
    first, best, degraded, accepted = memory.load_evolution_tree(run_dir)
    assert [node.diagnosis for node in (first, best, degraded, accepted)] == offline.reports
    assert [node.status for node in (first, best, degraded, accepted)] == [
        NodeStatus.ACCEPTED,
        NodeStatus.REFINED,
        NodeStatus.REVERTED,
        NodeStatus.ACCEPTED,
    ]
    assert first.action == accepted.action == AgentDecision.ACCEPT
    assert best.seed_id == degraded.seed_id == accepted.seed_id != first.seed_id
    assert accepted.parent_id == accepted.base_node_id == best.node_id
    assert accepted.reverted_from == degraded.node_id
    assert best.code is not None and accepted.code is not None
    assert accepted.code == degraded.code
    assert accepted.code_diff == compute_code_diff(
        best.code, accepted.code, fromfile=f"{best.node_id}.py", tofile=f"{accepted.node_id}.py"
    )
    assert accepted.code_diff
    assert offline.sandbox.call_args.kwargs["parent_code"] == best.code

    assert offline.pools[0] == {}
    assert list(offline.pools[-1]) == [first.node_id]
    df = offline.sandbox.call_args_list[0].args[1]
    expected, _ = factors.execute_factor_in_sandbox(factors.SCALED, df)
    assert expected is not None
    assert_series_equal(offline.pools[1][first.node_id], (-expected).rename(first.node_id))
    experiences = memory.load_experience_memory(run_dir)
    assert [entry.node_id for entry in experiences] == [
        first.node_id,
        degraded.node_id,
        accepted.node_id,
    ]
    assert [offline.role_calls(role).call_count for role in ROLES] == [2, 4, 4, 2]

    diagnosis_calls = offline.role_calls("diagnostician").call_args_list
    diagnosis_contexts = [
        json.JSONDecoder().raw_decode(call.kwargs["user_prompt"])[0] for call in diagnosis_calls
    ]
    assert diagnosis_contexts[-1]["reverted"] is True
    assert diagnosis_contexts[-1]["best_node"]["node_id"] == best.node_id
    assert diagnosis_contexts[-1]["current_node"]["node_id"] == degraded.node_id
    coverage = memory.load_chapter_coverage(run_dir)
    assert coverage is not None
    if ablation == "no_rag":
        for lookup in (offline.idea_search, offline.remediation_search, offline.chapter_lookup):
            lookup.assert_not_called()
        for role in ROLES:
            assert all(not call.kwargs["tools"] for call in offline.role_calls(role).call_args_list)
        for node in (first, best, degraded, accepted):
            assert node.derivation_type == DerivationType.FIRST_PRINCIPLES
            assert node.source_claim == node.rag_citations == []
        assert coverage.entries == []
    else:
        assert offline.idea_search.called and offline.chapter_lookup.called
        assert all(
            call.kwargs["view"] == "mechanism_card" for call in offline.idea_search.call_args_list
        )
        assert all(
            call.kwargs["include_raw_formula"] for call in offline.chapter_lookup.call_args_list
        )
        assert any(entry.accepted_count > 0 for entry in coverage.entries)

    if ablation == "full":
        assert offline.remediation_search.called
        assert {tool.name for tool in diagnosis_calls[0].kwargs["tools"]} == {
            "search_remediation",
            "search_alpha_ideas",
        }
        assert diagnosis_contexts[0]["current_node"]["diagnosis"]["decay_symptoms"]
    if ablation == "no_diagnosis":
        offline.remediation_search.assert_not_called()
        assert all(not call.kwargs["tools"] for call in diagnosis_calls)
        for context, call in zip(diagnosis_contexts, diagnosis_calls, strict=True):
            for node_context in [
                context["current_node"],
                context["best_node"],
                *context["seed_history"],
            ]:
                diagnosis = node_context["diagnosis"]
                assert set(diagnosis) == {"train", "valid", "fitness_score", "gate_passed"}
                assert (
                    set(diagnosis["train"])
                    == set(diagnosis["valid"])
                    == {"ic", "rank_ic", "rank_icir", "net_sharpe"}
                )
            assert context["experiences"]
            assert all(
                set(entry) == {"factor_family", "revision_type", "delta_fitness", "lesson"}
                for entry in context["experiences"]
            )
            assert "Scripted fine-grained gate reason" not in call.kwargs["user_prompt"]
        assert degraded.diagnosis is not None and degraded.diagnosis.decay_symptoms
        assert degraded.diagnosis.gate.reasons == ["Scripted fine-grained gate reason"]


def test_live_demo_completes_one_seed_with_the_requested_topic(offline: OfflineRun) -> None:
    config = offline.config(budget=3)
    offline.script(codes=[factors.SCALED], scores=[(0.8, True, 1)])
    run_dir = graph.run_single_seed_demo(config, exp_id=EXP_ID, topic="opening liquidity")
    manifest = memory.load_manifest(run_dir)
    assert (manifest.status, manifest.evaluated, manifest.ablation_name) == (
        "completed",
        1,
        "live_demo",
    )
    assert config.evolution.ablation_name != manifest.ablation_name
    calls = offline.role_calls("researcher")
    assert calls.call_count == 1 and "opening liquidity" in calls.call_args.kwargs["user_prompt"]
    assert memory.load_events(run_dir)[-1].stage == "finish"


def test_resume_does_not_mix_prompt_versions(offline: OfflineRun) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED], scores=[(0.8, True, 1)])
    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)
    (run_dir / "prompts/v1/critic.md").write_text("Different instructions", encoding="utf-8")
    config.evolution.budget += 1
    with pytest.raises(ValueError, match="changed prompt critic"):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)
    assert offline.role_calls("researcher").call_count == 1


def test_no_evolution_ends_each_seed_after_one_evaluation(offline: OfflineRun) -> None:
    config = offline.config("no_evolution")
    assert config.evolution.max_iter_per_seed == 1
    offline.script(codes=[factors.SPREAD, factors.SCALED])

    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)

    _terminal_checkpoint(run_dir, "completed", evaluated=2)
    offline.role_calls("diagnostician").assert_not_called()
    abandoned, accepted = memory.load_evolution_tree(run_dir)
    assert abandoned.status == NodeStatus.ABANDONED and abandoned.action == AgentDecision.ABANDON
    assert accepted.status == NodeStatus.ACCEPTED and accepted.action == AgentDecision.ACCEPT
    assert [abandoned.seed_id, accepted.seed_id] == [format_seed_id(1), format_seed_id(2)]
    assert abandoned.iteration == accepted.iteration == 0
    assert [abandoned.diagnosis, accepted.diagnosis] == offline.reports
    assert [len(node.source_claim) for node in (abandoned, accepted)] == [1, 2]
    assert offline.chapter_lookup.call_count == 3


def test_budget_counts_only_evaluated_nodes(offline: OfflineRun) -> None:
    config = offline.config(budget=2)
    offline.script(
        codes=[factors.LOOKAHEAD, factors.SCALED, factors.SPREAD],
        reviews=[CriticDecision.REJECT, CriticDecision.APPROVE, CriticDecision.APPROVE],
    )

    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)

    _terminal_checkpoint(run_dir, "completed", evaluated=2)
    nodes = memory.load_evolution_tree(run_dir)
    assert [node.status for node in nodes] == [
        NodeStatus.REJECTED,
        NodeStatus.SANDBOX_FAILED,
        NodeStatus.ACCEPTED,
        NodeStatus.ABANDONED,
    ]
    assert sum(node.diagnosis is not None for node in nodes) == 2
    assert offline.sandbox.call_count == 3
    offline.role_calls("diagnostician").assert_not_called()


@pytest.mark.parametrize("exp_id", ["", " \t", ".", "..", "../escape", "a/b", "a\\b", "abc\0def"])
def test_invalid_exp_id_is_rejected_before_data_or_disk(offline: OfflineRun, exp_id: str) -> None:
    before = set(offline.runs_dir.parent.rglob("*"))
    with pytest.raises(ValueError, match="exp_id"):
        graph.run_evolution_loop(offline.config(), exp_id=exp_id)
    offline.market_loader.assert_not_called()
    assert set(offline.runs_dir.parent.rglob("*")) == before


@pytest.mark.parametrize("budget", [0, -1])
def test_invalid_budget_is_rejected_before_data_or_disk(offline: OfflineRun, budget: int) -> None:
    with pytest.raises(ValueError, match="budget"):
        graph.run_evolution_loop(offline.config(budget=budget), exp_id=EXP_ID)
    offline.market_loader.assert_not_called()
    assert not offline.runs_dir.exists()


def test_existing_run_is_rejected_without_modifying_artifacts(offline: OfflineRun) -> None:
    offline.run_dir.mkdir(parents=True)
    existing = offline.run_dir / "manifest.json"
    existing.write_text("existing manifest", encoding="utf-8")
    before = existing.stat()

    with pytest.raises(FileExistsError) as raised:
        graph.run_evolution_loop(offline.config(), exp_id=EXP_ID)

    assert str(raised.value) == f"Run directory already exists: {offline.run_dir}"
    offline.market_loader.assert_not_called()
    assert list(offline.run_dir.iterdir()) == [existing]
    assert existing.stat().st_mtime_ns == before.st_mtime_ns
    assert existing.read_text(encoding="utf-8") == "existing manifest"


def test_misaligned_features_are_rejected_before_creating_run(offline: OfflineRun) -> None:
    config = offline.config()
    offline.alpha_loader.return_value = market.load_alpha158(config.base).iloc[::-1]

    with pytest.raises(ValueError, match="misaligned"):
        graph.run_evolution_loop(config, exp_id=EXP_ID)

    offline.evaluator_factory.assert_not_called()
    assert not offline.runs_dir.exists()


@pytest.mark.parametrize("interrupted", [False, True], ids=["llm-retries-exhausted", "interrupt"])
def test_fault_checkpoints_a_durable_mid_seed_cursor(
    offline: OfflineRun, interrupted: bool
) -> None:
    config = offline.config(budget=3)
    if interrupted:
        error: BaseException = KeyboardInterrupt()
        offline.script(codes=[factors.SPREAD, factors.LOOKAHEAD, error], revisions=[_revision()])
        expected_statuses = [NodeStatus.REFINED, NodeStatus.SANDBOX_FAILED]
    else:
        error = llm.LLMInvocationError("diagnostician exhausted retries")
        offline.script(
            codes=[factors.SPREAD, factors.SCALED],
            revisions=[_revision(), error],
            scores=[(0.11, False, 1), (0.04, False, 1)],
        )
        expected_statuses = [NodeStatus.REFINED, NodeStatus.REVERTED]

    with pytest.raises(type(error)) as raised:
        graph.run_evolution_loop(config, exp_id=EXP_ID)

    assert raised.value is error
    evaluated = 1 if interrupted else 2
    manifest = _terminal_checkpoint(
        offline.run_dir, "paused" if interrupted else "failed", evaluated=evaluated
    )
    nodes = memory.load_evolution_tree(offline.run_dir)
    assert [node.status for node in nodes] == expected_statuses
    assert manifest.resume_from_node_id == nodes[evaluated - 1].node_id
    finish = memory.load_events(offline.run_dir)[-1]
    assert finish.message == ("KeyboardInterrupt" if interrupted else str(error))
    usage = load_usage_summary(offline.run_dir / "usage.json")
    assert usage.total_requests == sum(offline.role_calls(role).call_count for role in ROLES)
    assert usage.total_input_tokens == 7 * usage.total_requests
    assert usage.roles["diagnostician"].retries == (
        0 if interrupted else config.llm.roles.diagnostician.max_retries
    )
    coverage = memory.load_chapter_coverage(offline.run_dir)
    assert coverage is not None
    assert coverage == memory.aggregate_chapter_coverage(
        EXP_ID, nodes, updated_at=coverage.updated_at
    )


@pytest.mark.parametrize("reset", [False, True], ids=["five-failures", "evaluation-resets-counter"])
def test_circuit_breaker_stops_after_five_consecutive_empty_seeds(
    offline: OfflineRun, reset: bool
) -> None:
    config = offline.config(budget=2)
    config.evolution.max_critic_retries = 0
    reviews = [CriticDecision.REJECT] * 5
    if reset:
        reviews = [CriticDecision.REJECT] * 4 + [CriticDecision.APPROVE] + reviews
    offline.script(codes=[factors.SCALED] if reset else [], reviews=reviews)
    message = "Circuit breaker tripped: 5 consecutive seeds finished without any valid evaluation."

    with pytest.raises(RuntimeError, match="Circuit breaker tripped") as raised:
        graph.run_evolution_loop(config, exp_id=EXP_ID)

    assert str(raised.value) == message
    manifest = _terminal_checkpoint(offline.run_dir, "failed", evaluated=int(reset))
    assert manifest.resume_from_node_id is None
    assert memory.load_events(offline.run_dir)[-1].message == message
    assert [node.seed_id for node in memory.load_evolution_tree(offline.run_dir)] == [
        format_seed_id(index) for index in range(1, len(reviews) + 1)
    ]
    assert offline.sandbox.call_count == int(reset)
    assert load_usage_summary(offline.run_dir / "usage.json").total_requests == (
        len(reviews) * 2 + int(reset)
    )


def test_callbacks_and_manifests_follow_durable_artifacts(
    offline: OfflineRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = offline.config("no_diagnosis", budget=3)
    offline.script(codes=[factors.SPREAD, factors.SCALED, factors.SCALED], revisions=[_revision()])
    delivered: list[EventRecord] = []
    checkpoints: list[RunManifest] = []

    def on_event(event: EventRecord) -> None:
        delivered.append(event)
        assert memory.load_events(offline.run_dir) == delivered

    def inspect_checkpoint(run_dir: Path, manifest: RunManifest) -> Path:
        assert memory.load_events(run_dir)[-1].event_id == manifest.last_event_id
        assert (run_dir / "config_snapshot.yaml").is_file()
        nodes = memory.load_evolution_tree(run_dir)
        assert sum(node.diagnosis is not None for node in nodes) == manifest.evaluated
        assert [entry.node_id for entry in memory.load_experience_memory(run_dir)] == [
            node.node_id for node in nodes if node.status == NodeStatus.ACCEPTED
        ]
        usage = load_usage_summary(run_dir / "usage.json")
        assert usage.total_requests == 3 * manifest.evaluated
        if manifest.evaluated == 0:
            assert usage == UsageSummary(exp_id=EXP_ID)
        coverage = memory.load_chapter_coverage(run_dir)
        assert coverage is not None
        assert sum(entry.explored_count for entry in coverage.entries) == sum(
            len({(claim.book, claim.chapter) for claim in node.source_claim}) for node in nodes
        )
        checkpoints.append(manifest)
        return memory.save_manifest(run_dir, manifest)

    build = Mock(wraps=graph.build_evolution_graph)
    monkeypatch.setattr(graph, "build_evolution_graph", build)
    monkeypatch.setattr(graph, "save_manifest", inspect_checkpoint)

    services = graph.default_evolution_services(config)
    run_dir = graph._run_evolution_loop(config, exp_id=EXP_ID, services=services, on_event=on_event)

    build.assert_called_once()
    assert build.call_args.kwargs["on_event"] is on_event
    assert build.call_args.kwargs["services"] is services
    assert run_dir == offline.run_dir
    assert memory.load_events(run_dir) == delivered
    stages = ["critic_review", "coding", "sandbox", "diagnosing", "decision"]
    assert [event.stage for event in delivered] == [
        "start",
        "hypothesis",
        *stages,
        "revision_plan",
        *stages,
        "hypothesis",
        *stages,
        "finish",
    ]
    assert [event.event_id for event in delivered] == [
        f"event-{index}" for index in range(1, len(delivered) + 1)
    ]
    assert [(manifest.status, manifest.evaluated) for manifest in checkpoints] == [
        ("running", 0),
        ("running", 2),
        ("running", 3),
        ("completed", 3),
    ]
    for seed_index, call in enumerate(offline.role_calls("researcher").call_args_list, start=1):
        prompt, _ = json.JSONDecoder().raw_decode(call.kwargs["user_prompt"])
        assert prompt["exploration_mode"] == schedule_exploration_mode_for_seed(
            seed_index,
            config.evolution.exploration_quotas,
            random_seed=config.base.random_seed,
            use_idea_rag=config.evolution.use_idea_rag,
        )


@pytest.mark.parametrize("budget", [1, 2])
def test_gate_callback_failure_does_not_repeat_evaluation(offline: OfflineRun, budget: int) -> None:
    config = offline.config(budget=budget)
    offline.script(codes=[factors.SPREAD, factors.SCALED], revisions=[_revision()])
    error = RuntimeError("event consumer failed during diagnosis")

    def on_event(event: EventRecord) -> None:
        if event.stage == "diagnosing":
            (node,) = memory.load_evolution_tree(offline.run_dir)
            assert node.node_id == event.node_id and node.diagnosis == offline.reports[0]
            raise error

    with pytest.raises(RuntimeError) as raised:
        graph._run_evolution_loop(config, exp_id=EXP_ID, on_event=on_event)

    assert raised.value is error
    (first,) = memory.load_evolution_tree(offline.run_dir)
    manifest = _terminal_checkpoint(offline.run_dir, "failed", evaluated=1)
    assert manifest.resume_from_node_id == (first.node_id if budget > 1 else None)
    assert load_usage_summary(offline.run_dir / "usage.json").total_requests == 3

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    nodes = memory.load_evolution_tree(offline.run_dir)
    assert (
        len(offline.reports)
        == len(nodes)
        == memory.load_manifest(offline.run_dir).evaluated
        == budget
    )
    assert nodes[0] == first and nodes[-1].seed_id == first.seed_id
    events = memory.load_events(offline.run_dir)
    assert [e.stage for e in events if e.node_id == first.node_id][-2:] == [
        "diagnosing",
        "decision",
    ]
    assert [e.node_id for e in events if e.event_type == "gate_evaluated"] == [
        node.node_id for node in nodes
    ]


def _saved_artifacts(run_dir: Path) -> dict[Path, tuple[bytes, int]]:
    return {
        path.relative_to(run_dir): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in run_dir.rglob("*")
        if path.is_file()
    }


def _resumed_events(
    run_dir: Path, prior_events: list[EventRecord], *, before: int, budget: int
) -> list[EventRecord]:
    events = memory.load_events(run_dir)
    assert events[: len(prior_events)] == prior_events
    assert [event.event_id for event in events] == [
        f"event-{seq}" for seq in range(1, len(events) + 1)
    ]
    resumed = events[len(prior_events) :]
    assert resumed[0].stage == "start"
    assert resumed[0].message == "Resuming evolution run."
    assert resumed[0].payload == RunPayload(status="running", budget=budget, evaluated=before)
    assert resumed[-1].stage == "finish"
    assert resumed[-1].payload == RunPayload(status="completed", budget=budget, evaluated=budget)
    manifest = memory.load_manifest(run_dir)
    assert manifest.status == "completed" and manifest.evaluated == manifest.budget == budget
    assert manifest.last_event_id == resumed[-1].event_id
    assert manifest.resume_from_node_id is None
    return resumed


def test_resume_refined_node_rebuilds_signed_pool_and_continues_usage(
    offline: OfflineRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = offline.config(budget=3)
    offline.script(
        codes=[factors.SCALED, factors.SPREAD],
        revisions=[llm.LLMInvocationError("diagnostician crashed")],
        scores=[(0.14, True, -1), (0.11, False, 1)],
    )
    with pytest.raises(llm.LLMInvocationError, match="diagnostician crashed"):
        graph.run_evolution_loop(config, exp_id=EXP_ID)

    run_dir = offline.run_dir
    first, refined = memory.load_evolution_tree(run_dir)
    assert first.status == NodeStatus.ACCEPTED and refined.status == NodeStatus.REFINED
    manifest = _terminal_checkpoint(run_dir, "failed", evaluated=2)
    assert manifest.resume_from_node_id == refined.node_id
    prior_events = memory.load_events(run_dir)
    prior_usage = load_usage_summary(run_dir / "usage.json")
    prior_experiences = memory.load_experience_memory(run_dir)
    research_count = offline.role_calls("researcher").call_count
    offline.sandbox.reset_mock()
    offline.script(codes=[factors.SCALED], revisions=[_revision()])
    checkpoints = Mock(wraps=memory.save_manifest)
    monkeypatch.setattr(graph, "save_manifest", checkpoints)

    assert graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True) == run_dir

    old_first, old_refined, accepted = memory.load_evolution_tree(run_dir)
    assert (old_first, old_refined) == (first, refined)
    assert accepted.status == NodeStatus.ACCEPTED
    assert accepted.seed_id == refined.seed_id == format_seed_id(2)
    assert accepted.iteration == 1
    assert accepted.parent_id == accepted.base_node_id == refined.node_id
    assert offline.role_calls("researcher").call_count == research_count
    assert offline.sandbox.call_count == 2
    rebuild, evaluation = offline.sandbox.call_args_list
    assert rebuild.args[0] == first.code and rebuild.kwargs["parent_code"] is None
    assert evaluation.kwargs["parent_code"] == refined.code
    signal, _ = factors.execute_factor_in_sandbox(factors.SCALED, rebuild.args[1])
    assert signal is not None
    assert list(offline.pools[-1]) == [first.node_id]
    assert_series_equal(offline.pools[-1][first.node_id], (-signal).rename(first.node_id))

    resumed = _resumed_events(run_dir, prior_events, before=2, budget=3)
    assert resumed[1].stage == "revision_plan" and resumed[1].role == "diagnostician"
    saved = [call.args[1] for call in checkpoints.call_args_list]
    assert [(m.status, m.evaluated, m.resume_from_node_id) for m in saved] == [
        ("running", 2, refined.node_id),
        ("running", 3, None),
        ("completed", 3, None),
    ]
    usage = load_usage_summary(run_dir / "usage.json")
    assert usage.total_requests == prior_usage.total_requests + 3
    assert usage.total_input_tokens == prior_usage.total_input_tokens + 21
    assert usage.total_output_tokens == prior_usage.total_output_tokens + 9
    assert usage.total_retries == prior_usage.total_retries
    experiences = memory.load_experience_memory(run_dir)
    assert experiences[:-1] == prior_experiences and experiences[-1].node_id == accepted.node_id
    assert experiences[-1].factor_family == FactorFamily.REVERSAL
    assert any(
        event.stage == "hypothesis"
        and event.seed_id == refined.seed_id
        and event.message == "factor_family=reversal"
        for event in prior_events
    )
    prompt, _ = json.JSONDecoder().raw_decode(
        offline.role_calls("diagnostician").call_args.kwargs["user_prompt"]
    )
    assert prompt["factor_family"] == FactorFamily.REVERSAL.value


@pytest.mark.parametrize("cursor", ["recorded", "missing", "stale"])
def test_resume_reverted_node_recovers_best_branch(offline: OfflineRun, cursor: str) -> None:
    config = offline.config(budget=3)
    offline.script(
        codes=[factors.SPREAD, factors.SCALED],
        revisions=[_revision(), KeyboardInterrupt()],
        scores=[(0.11, False, 1), (0.04, False, 1)],
    )
    with pytest.raises(KeyboardInterrupt):
        graph.run_evolution_loop(config, exp_id=EXP_ID)

    run_dir = offline.run_dir
    best, reverted = memory.load_evolution_tree(run_dir)
    manifest = _terminal_checkpoint(run_dir, "paused", evaluated=2)
    assert reverted.status == NodeStatus.REVERTED
    assert manifest.resume_from_node_id == reverted.node_id
    if cursor != "recorded":
        manifest.resume_from_node_id = best.node_id if cursor == "stale" else None
        memory.save_manifest(run_dir, manifest)
    prior_events = memory.load_events(run_dir)
    offline.script(codes=[factors.SCALED], revisions=[_revision()])

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    old_best, old_reverted, child = memory.load_evolution_tree(run_dir)
    assert (old_best, old_reverted) == (best, reverted)
    assert child.iteration == 2 and child.status == NodeStatus.ACCEPTED
    assert child.parent_id == child.base_node_id == best.node_id
    assert child.reverted_from == reverted.node_id
    assert offline.sandbox.call_args.kwargs["parent_code"] == best.code
    assert best.code is not None and child.code is not None
    assert child.code_diff == compute_code_diff(
        best.code, child.code, fromfile=f"{best.node_id}.py", tofile=f"{child.node_id}.py"
    )
    prompt, _ = json.JSONDecoder().raw_decode(
        offline.role_calls("diagnostician").call_args.kwargs["user_prompt"]
    )
    assert prompt["current_node"]["node_id"] == reverted.node_id
    assert prompt["factor_family"] == FactorFamily.REVERSAL.value
    _resumed_events(run_dir, prior_events, before=2, budget=3)


def test_resume_preserves_spent_critic_and_sandbox_attempts(offline: OfflineRun) -> None:
    config = offline.config(budget=2)
    offline.script(
        codes=[factors.SPREAD, factors.LOOKAHEAD, KeyboardInterrupt()],
        reviews=[CriticDecision.APPROVE, CriticDecision.REJECT, CriticDecision.APPROVE],
        revisions=[_revision(), _revision()],
    )
    with pytest.raises(KeyboardInterrupt):
        graph.run_evolution_loop(config, exp_id=EXP_ID)

    prior_nodes = memory.load_evolution_tree(offline.run_dir)
    refined, rejection, sandbox_failure = prior_nodes
    assert rejection.status == NodeStatus.REJECTED
    assert sandbox_failure.status == NodeStatus.SANDBOX_FAILED
    assert _terminal_checkpoint(offline.run_dir, "paused", evaluated=1).resume_from_node_id == (
        refined.node_id
    )
    offline.script(codes=[factors.SCALED], revisions=[_revision()])

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    nodes = memory.load_evolution_tree(offline.run_dir)
    assert nodes[:-1] == prior_nodes
    assert nodes[-1].node_id == format_node_id(
        seed_index=1, iteration=1, critic_attempt=1, coder_attempt=1
    )
    assert nodes[-1].status == NodeStatus.ACCEPTED and nodes[-1].parent_id == refined.node_id
    assert (
        "Sandbox feedback from attempt 1"
        in offline.role_calls("coder").call_args.kwargs["user_prompt"]
    )
    prompt, _ = json.JSONDecoder().raw_decode(
        offline.role_calls("diagnostician").call_args.kwargs["user_prompt"]
    )
    assert rejection.critic_review is not None
    assert prompt["prior_critic_feedback"] == [rejection.critic_review.model_dump(mode="json")]


@pytest.mark.parametrize("extend_budget", [False, True], ids=["paused", "larger-budget"])
def test_resume_starts_at_next_seed_after_terminal_node(
    offline: OfflineRun, extend_budget: bool
) -> None:
    config = offline.config(budget=1 if extend_budget else 2)
    offline.script(codes=[factors.SCALED])
    if extend_budget:
        graph.run_evolution_loop(config, exp_id=EXP_ID)
        config.evolution.budget = 2
    else:
        offline.replies["researcher"] = iter([_hypothesis(), KeyboardInterrupt()])
        with pytest.raises(KeyboardInterrupt):
            graph.run_evolution_loop(config, exp_id=EXP_ID)
        manifest = _terminal_checkpoint(offline.run_dir, "paused", evaluated=1)
        assert manifest.resume_from_node_id is None

    run_dir = offline.run_dir
    (first,) = memory.load_evolution_tree(run_dir)
    prior_events = memory.load_events(run_dir)
    snapshot_before = _saved_artifacts(run_dir)[Path("config_snapshot.yaml")]
    offline.script(codes=[factors.SCALED])
    offline.sandbox.reset_mock()

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    old_first, second = memory.load_evolution_tree(run_dir)
    assert old_first == first and first.status == second.status == NodeStatus.ACCEPTED
    assert first.seed_id == format_seed_id(1) and second.seed_id == format_seed_id(2)
    assert second.iteration == 0 and second.parent_id is None
    assert offline.sandbox.call_count == 2
    assert offline.sandbox.call_args_list[0].args[0] == first.code
    assert list(offline.pools[-1]) == [first.node_id]
    resumed = _resumed_events(run_dir, prior_events, before=1, budget=2)
    assert resumed[1].stage == "hypothesis" and resumed[1].seed_id == second.seed_id
    snapshot_path = run_dir / "config_snapshot.yaml"
    if extend_budget:
        assert load_experiment_config(snapshot_path).evolution.budget == 2
    else:
        assert (snapshot_path.read_bytes(), snapshot_path.stat().st_mtime_ns) == snapshot_before


def test_resume_cannot_switch_auth_provider(offline: OfflineRun) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    graph.run_evolution_loop(config, exp_id=EXP_ID)
    config.llm.provider.protocol = "codex_oauth"
    with pytest.raises(ValueError, match=r"llm\.provider\.protocol does not match"):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)


def test_resume_does_not_follow_cursor_into_a_terminal_seed(offline: OfflineRun) -> None:
    config = offline.config(budget=2)
    offline.script(codes=[factors.SPREAD, factors.SCALED], revisions=[_revision()])
    graph.run_evolution_loop(config, exp_id=EXP_ID)
    refined, terminal = memory.load_evolution_tree(offline.run_dir)
    assert refined.status == NodeStatus.REFINED and terminal.status == NodeStatus.ACCEPTED
    manifest = memory.load_manifest(offline.run_dir)
    manifest.status = "running"
    manifest.evaluated = 1
    manifest.resume_from_node_id = refined.node_id
    memory.save_manifest(offline.run_dir, manifest)
    config.evolution.budget = 3
    offline.script(codes=[factors.SCALED])

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    assert memory.load_evolution_tree(offline.run_dir)[-1].seed_id == format_seed_id(2)
    assert offline.role_calls("diagnostician").call_count == 1


def test_resume_does_not_repeat_an_abandoned_revision_after_another_pause(
    offline: OfflineRun,
) -> None:
    config = offline.config(budget=2)
    offline.script(codes=[factors.SPREAD], revisions=[KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        graph.run_evolution_loop(config, exp_id=EXP_ID)

    run_dir = offline.run_dir
    (refined,) = memory.load_evolution_tree(run_dir)
    assert memory.load_manifest(run_dir).resume_from_node_id == refined.node_id
    abandon = _revision().model_copy(
        update={"decision": AgentDecision.ABANDON, "creative_extension": None}
    )
    offline.script(revisions=[abandon])
    offline.replies["researcher"] = iter([KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    assert memory.load_manifest(run_dir).resume_from_node_id is None
    decision = memory.load_events(run_dir)[-2]
    assert decision.stage == "decision" and decision.node_id == refined.node_id
    assert decision.payload == NodePayload(status=NodeStatus.ABANDONED, evaluated=1)
    offline.script(codes=[factors.SCALED])

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    old, new = memory.load_evolution_tree(run_dir)
    assert old.node_id == refined.node_id and old.diagnosis == refined.diagnosis
    assert old.status == NodeStatus.ABANDONED and old.action == AgentDecision.ABANDON
    assert new.seed_id == format_seed_id(2)
    assert offline.role_calls("diagnostician").call_count == 2


@pytest.mark.parametrize("missing", ["directory", "manifest.json", "config_snapshot.yaml"])
def test_resume_requires_run_metadata(offline: OfflineRun, missing: str) -> None:
    config = offline.config(budget=1)
    if missing != "directory":
        offline.script(codes=[factors.SCALED])
        graph.run_evolution_loop(config, exp_id=EXP_ID)
        (offline.run_dir / missing).unlink()
    offline.market_loader.reset_mock()
    before = _saved_artifacts(offline.run_dir)

    with pytest.raises(FileNotFoundError, match=missing):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    assert _saved_artifacts(offline.run_dir) == before
    offline.market_loader.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "ablation_name",
        "splits",
        "random_seed",
        "budget",
        "exp_id",
        "min_valid_rank_ic",
        "embedding.model",
        "alpha_idea_index_dir",
        "max_iter_per_seed",
    ],
)
def test_resume_rejects_incompatible_metadata_without_writes(
    offline: OfflineRun, field: str
) -> None:
    config = offline.config(budget=2)
    offline.script(codes=[factors.SCALED, factors.SCALED])
    graph.run_evolution_loop(config, exp_id=EXP_ID)
    if field == "ablation_name":
        config.evolution.ablation_name = "no_rag"
    elif field == "splits":
        config.base.splits.test.end_date += timedelta(days=1)
    elif field == "random_seed":
        config.base.random_seed += 1
    elif field == "budget":
        config.evolution.budget = 1
    elif field == "exp_id":
        manifest = memory.load_manifest(offline.run_dir)
        manifest.exp_id = "different-run"
        memory.save_manifest(offline.run_dir, manifest)
    else:
        config.evolution.budget += 1
        if field == "min_valid_rank_ic":
            config.evolution.gate.min_valid_rank_ic = 0.9
        elif field == "embedding.model":
            config.llm.embedding.model = "different-model"
        elif field == "alpha_idea_index_dir":
            config.rag.libraries.alpha_idea_index_dir = "different-index"
        else:
            config.evolution.max_iter_per_seed += 1
    offline.market_loader.reset_mock()
    before = _saved_artifacts(offline.run_dir)

    with pytest.raises(ValueError, match=field):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    assert _saved_artifacts(offline.run_dir) == before
    offline.market_loader.assert_not_called()


@pytest.mark.parametrize("corrupt_field", [None, "code", "diagnosis"])
def test_resume_fails_if_an_accepted_factor_cannot_be_rebuilt(
    offline: OfflineRun, corrupt_field: str | None
) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    graph.run_evolution_loop(config, exp_id=EXP_ID)
    (first,) = memory.load_evolution_tree(offline.run_dir)
    config.evolution.budget = 2
    if corrupt_field is not None:
        first = first.model_copy(update={corrupt_field: None})
        (offline.run_dir / "evolution_tree.jsonl").write_text(first.model_dump_json() + "\n")
    offline.sandbox.reset_mock()
    offline.client_factory.reset_mock()
    offline.sandbox.side_effect = lambda *args, **kwargs: (
        None,
        SandboxReport(
            passed=False, runtime_seconds=0.0, error_message="historical factor failed sandbox"
        ),
    )
    before = _saved_artifacts(offline.run_dir)

    if corrupt_field is None:
        with pytest.raises(
            RuntimeError, match=f"{first.node_id!r}.*historical factor failed sandbox"
        ):
            graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)
        offline.sandbox.assert_called_once()
    else:
        with pytest.raises(ValueError, match=f"{first.node_id!r}.*{corrupt_field}"):
            graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)
        offline.sandbox.assert_not_called()
    offline.client_factory.assert_not_called()
    assert _saved_artifacts(offline.run_dir) == before


def test_resume_completed_run_is_read_only(offline: OfflineRun) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)
    before = _saved_artifacts(run_dir)
    offline.market_loader.reset_mock()
    offline.sandbox.reset_mock()

    assert graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True) == run_dir

    assert _saved_artifacts(run_dir) == before
    offline.market_loader.assert_not_called()
    offline.sandbox.assert_not_called()


def test_resume_snapshot_write_failure_preserves_previous_metadata(
    offline: OfflineRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)
    before = _saved_artifacts(run_dir)
    config.evolution.budget = 2

    def fail_snapshot(config: ExperimentConfig, path: Path) -> Path:
        path.write_text("partial snapshot", encoding="utf-8")
        raise OSError("snapshot write interrupted")

    monkeypatch.setattr(graph, "save_config_snapshot", fail_snapshot)
    with pytest.raises(OSError, match="snapshot write interrupted"):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    assert _saved_artifacts(run_dir) == before


def test_resume_rejects_budget_decrease_even_above_evaluated(offline: OfflineRun) -> None:
    config = offline.config(budget=3)
    offline.script(codes=[factors.SCALED, KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        graph.run_evolution_loop(config, exp_id=EXP_ID)
    before = _saved_artifacts(offline.run_dir)
    offline.market_loader.reset_mock()
    config.evolution.budget = 2
    with pytest.raises(ValueError, match="budget"):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)
    offline.market_loader.assert_not_called()
    assert _saved_artifacts(offline.run_dir) == before


def test_resume_reconciles_budget_with_nodes_durable_ahead_of_manifest(offline: OfflineRun) -> None:
    config = offline.config(budget=2)
    offline.script(codes=[factors.SCALED, factors.SCALED])
    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)
    manifest = memory.load_manifest(run_dir)
    manifest.status = "running"
    manifest.evaluated = 1
    manifest.last_event_id = "event-1"
    memory.save_manifest(run_dir, manifest)
    prior_events = memory.load_events(run_dir)
    before = _saved_artifacts(run_dir)
    offline.sandbox.reset_mock()

    smaller_budget = offline.config(budget=1)
    with pytest.raises(ValueError, match="budget cannot decrease"):
        graph.run_evolution_loop(smaller_budget, exp_id=EXP_ID, resume=True)
    assert _saved_artifacts(run_dir) == before

    assert graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True) == run_dir

    assert offline.sandbox.call_count == 2
    assert all(call.kwargs["parent_code"] is None for call in offline.sandbox.call_args_list)
    saved = memory.load_manifest(run_dir)
    events = memory.load_events(run_dir)
    assert events[:-1] == prior_events
    assert saved.evaluated == 2 and saved.status == "completed"
    assert saved.resume_from_node_id is None
    assert events[-1].stage == "finish"
    assert events[-1].event_id == saved.last_event_id == f"event-{len(prior_events) + 1}"


@pytest.mark.parametrize("manifest_event_seq", [1, 200])
def test_resume_recovers_event_sequence_and_missing_summaries(
    offline: OfflineRun, manifest_event_seq: int
) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)
    prior_events = memory.load_events(run_dir)
    memory.append_event(run_dir, prior_events[-1].model_copy(update={"event_id": "event-100"}))
    manifest = memory.load_manifest(run_dir)
    manifest.last_event_id = f"event-{manifest_event_seq}"
    memory.save_manifest(run_dir, manifest)
    (run_dir / "usage.json").unlink()
    (run_dir / "chapter_coverage.json").unlink()
    config.evolution.budget = 2
    offline.script(codes=[factors.SCALED])

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    resumed = memory.load_events(run_dir)[len(prior_events) + 1 :]
    assert resumed[0].stage == "start"
    previous_seq = max(manifest_event_seq, 100)
    assert [event.event_id for event in resumed] == [
        f"event-{seq}" for seq in range(previous_seq + 1, previous_seq + len(resumed) + 1)
    ]
    assert load_usage_summary(run_dir / "usage.json").total_requests == 3
    coverage = memory.load_chapter_coverage(run_dir)
    assert coverage is not None
    assert (
        coverage.entries
        == memory.aggregate_chapter_coverage(EXP_ID, memory.load_evolution_tree(run_dir)).entries
    )


@pytest.mark.parametrize("code", [factors.SPREAD, factors.SCALED], ids=["abandon", "accept"])
def test_no_diagnosis_auto_lesson_only_contains_coarse_metrics(
    offline: OfflineRun, code: str
) -> None:
    offline.script(codes=[code])
    run_dir = graph.run_evolution_loop(offline.config("no_diagnosis", budget=1), exp_id=EXP_ID)

    (node,) = memory.load_evolution_tree(run_dir)
    (entry,) = memory.load_experience_memory(run_dir)
    assert node.diagnosis is not None and node.fitness_score is not None
    assert entry.lesson == (
        f"outcome={node.status.value}; valid_rank_ic={node.diagnosis.valid.rank_ic:.4f}; "
        f"valid_rank_icir={node.diagnosis.valid.rank_icir:.4f}; fitness={node.fitness_score:.4f}"
    )


def test_resume_rejects_mock_run_before_loading_or_writing(offline: OfflineRun) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)
    manifest = memory.load_manifest(run_dir)
    manifest.is_mock = True
    memory.save_manifest(run_dir, manifest)
    before = _saved_artifacts(run_dir)
    offline.market_loader.reset_mock()

    with pytest.raises(ValueError, match="Cannot resume a mock run"):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    assert _saved_artifacts(run_dir) == before
    offline.market_loader.assert_not_called()


def test_run_persists_rag_version_and_resume_keeps_it_after_republish(
    offline: OfflineRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = offline.config(budget=1)
    factory = Mock(wraps=graph.default_evolution_services)
    monkeypatch.setattr(graph, "default_evolution_services", factory)
    offline.script(codes=[factors.SCALED])
    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)
    assert load_run_index_version(run_dir) == OLD_INDEX_VERSION
    factory.assert_called_once_with(config, index_version=OLD_INDEX_VERSION)

    layout = _publish_offline_index(config, NEW_INDEX_VERSION)
    assert layout.published_version() == NEW_INDEX_VERSION
    config = offline.config(budget=2)
    offline.script(codes=[factors.SPREAD])
    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)
    factory.assert_called_with(config, index_version=OLD_INDEX_VERSION)
    assert load_run_index_version(run_dir) == OLD_INDEX_VERSION
    assert memory.load_manifest(run_dir).evaluated == 2

    for path in layout.archives(OLD_INDEX_VERSION).values():
        path.unlink()
    before = _saved_artifacts(run_dir)
    with pytest.raises(FileNotFoundError, match="Pinned RAG index archive is unavailable"):
        graph.run_evolution_loop(offline.config(budget=3), exp_id=EXP_ID, resume=True)
    assert _saved_artifacts(run_dir) == before


def test_legacy_rag_run_is_read_only_without_its_original_index_version(
    offline: OfflineRun,
) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)
    (run_dir / RUN_INDEX_VERSION_FILE).unlink()
    before = _saved_artifacts(run_dir)
    offline.market_loader.reset_mock()

    assert graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True) == run_dir
    with pytest.raises(ValueError, match="did not record its RAG index version"):
        graph.run_evolution_loop(offline.config(budget=2), exp_id=EXP_ID, resume=True)
    offline.market_loader.assert_not_called()
    assert _saved_artifacts(run_dir) == before


@pytest.mark.parametrize("ablation", ["no_rag", "full"])
def test_version_checks_apply_only_to_default_rag_services(offline: OfflineRun, ablation: str):
    config = offline.config(ablation, budget=1)
    IndexLayout(config.rag).pointer.unlink()
    services = None
    if ablation == "full":
        offline.market_loader.reset_mock()
        with pytest.raises(FileNotFoundError, match="No versioned RAG indexes"):
            graph.run_evolution_loop(config, exp_id=EXP_ID)
        offline.market_loader.assert_not_called()
        assert not offline.run_dir.exists()
        services = graph.default_evolution_services(config)

    offline.script(codes=[factors.SCALED])
    run_dir = graph._run_evolution_loop(config, exp_id=EXP_ID, services=services)
    assert memory.load_manifest(run_dir).status == "completed"
    assert load_run_index_version(run_dir) is None


@pytest.mark.parametrize("resume", [False, True], ids=["fresh", "resume"])
def test_active_run_rejects_overlapping_writer(offline: OfflineRun, resume: bool) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])

    def overlap_at_start(event: EventRecord) -> None:
        if event.stage == "start":
            before = _saved_artifacts(offline.run_dir)
            with pytest.raises(RuntimeError, match="already locked by another active evolution"):
                graph.run_evolution_loop(config, exp_id=EXP_ID, resume=resume)
            assert _saved_artifacts(offline.run_dir) == before

    graph._run_evolution_loop(config, exp_id=EXP_ID, on_event=overlap_at_start)

    offline.market_loader.assert_called_once()
    assert graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True) == offline.run_dir


def test_hard_exit_during_diagnostician_leaves_node_and_decision_ready_for_resume(
    offline: OfflineRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    class HardExit(BaseException):
        pass

    config = offline.config(budget=2)
    offline.script(codes=[factors.SPREAD])
    run_dir = offline.run_dir

    def exit_at_diagnostician(**kwargs: object) -> RevisionPlan:
        (refined,) = memory.load_evolution_tree(run_dir)
        assert refined.status == NodeStatus.REFINED and refined.action == AgentDecision.REFINE
        decision = memory.load_events(run_dir)[-1]
        assert decision.stage == "decision" and decision.node_id == refined.node_id
        assert decision.payload == NodePayload(status=NodeStatus.REFINED, evaluated=1)
        raise HardExit

    with monkeypatch.context() as patch:
        patch.setattr(graph, "run_diagnostician", exit_at_diagnostician)
        with pytest.raises(HardExit):
            graph.run_evolution_loop(config, exp_id=EXP_ID)

    (refined,) = memory.load_evolution_tree(run_dir)
    manifest = memory.load_manifest(run_dir)
    assert manifest.status == "running" and manifest.evaluated == 0
    prior_events = memory.load_events(run_dir)
    offline.script(codes=[factors.SCALED], revisions=[_revision()])

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    prior, accepted = memory.load_evolution_tree(run_dir)
    assert prior == refined and accepted.parent_id == refined.node_id
    assert accepted.node_id != refined.node_id and accepted.status == NodeStatus.ACCEPTED
    _resumed_events(run_dir, prior_events, before=1, budget=2)


def test_resume_reserves_streamed_revision_plan_node_id(offline: OfflineRun) -> None:
    config = offline.config(budget=2)
    offline.script(codes=[factors.SPREAD], revisions=[_revision()])

    def pause_at_plan(event: EventRecord) -> None:
        if event.stage == "revision_plan":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        graph._run_evolution_loop(config, exp_id=EXP_ID, on_event=pause_at_plan)

    prior = memory.load_events(offline.run_dir)
    (first_plan,) = (event for event in prior if event.stage == "revision_plan")
    assert first_plan.node_id == format_node_id(seed_index=1, iteration=1)
    offline.script(codes=[factors.SCALED], revisions=[_revision()])

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    resumed = _resumed_events(offline.run_dir, prior, before=1, budget=2)
    (replacement,) = (event for event in resumed if event.stage == "revision_plan")
    _, new_node = memory.load_evolution_tree(offline.run_dir)
    assert (
        replacement.node_id
        == new_node.node_id
        == format_node_id(seed_index=1, iteration=1, critic_attempt=1)
    )


def test_resume_at_budget_rejects_failed_pool_rebuild(offline: OfflineRun) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    run_dir = graph.run_evolution_loop(config, exp_id=EXP_ID)
    manifest = memory.load_manifest(run_dir)
    manifest.status = "paused"
    memory.save_manifest(run_dir, manifest)
    offline.sandbox.return_value = (
        None,
        SandboxReport(passed=False, runtime_seconds=0.0, error_message="cannot restore pool"),
    )
    before = _saved_artifacts(run_dir)

    with pytest.raises(
        RuntimeError, match="Failed to rebuild accepted pool factor.*cannot restore"
    ):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    assert _saved_artifacts(run_dir) == before


def test_resume_at_budget_recovers_missing_coverage_and_decision(
    offline: OfflineRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    class HardExit(BaseException):
        pass

    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    run_dir = offline.run_dir

    def exit_before_coverage(path: Path, coverage: ChapterCoverage) -> Path:
        if coverage.entries:
            raise HardExit
        return memory.update_chapter_coverage(path, coverage)

    with monkeypatch.context() as patch:
        patch.setattr(graph, "update_chapter_coverage", exit_before_coverage)
        with pytest.raises(HardExit):
            graph.run_evolution_loop(config, exp_id=EXP_ID)
    (accepted,) = memory.load_evolution_tree(run_dir)
    before = memory.load_events(run_dir)
    assert accepted.status == NodeStatus.ACCEPTED and before[-1].stage == "sandbox"
    offline.sandbox.reset_mock()

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    offline.sandbox.assert_called_once()
    gate, decision, finish = memory.load_events(run_dir)[len(before) :]
    assert gate.event_type == "gate_evaluated" and gate.node_id == accepted.node_id
    assert gate.payload.gate.passed
    (lesson,) = memory.load_experience_memory(run_dir)
    assert lesson.node_id == accepted.node_id and lesson.factor_family == FactorFamily.REVERSAL
    assert decision.stage == "decision" and decision.node_id == accepted.node_id
    assert decision.payload == NodePayload(status=NodeStatus.ACCEPTED, evaluated=1)
    assert finish.payload == RunPayload(status="completed", budget=1, evaluated=1)
    coverage = memory.load_chapter_coverage(run_dir)
    assert coverage is not None
    assert coverage.entries == memory.aggregate_chapter_coverage(EXP_ID, [accepted]).entries


def test_resume_does_not_reopen_reverted_node_with_abandon_action(offline: OfflineRun) -> None:
    config = offline.config(budget=3)
    abandon = _revision().model_copy(
        update={"decision": AgentDecision.ABANDON, "creative_extension": None}
    )
    offline.script(
        codes=[factors.SPREAD, factors.SCALED],
        revisions=[_revision(), abandon],
        scores=[(0.11, False, 1), (0.04, False, 1)],
    )
    offline.replies["researcher"] = iter([_hypothesis(), KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        graph.run_evolution_loop(config, exp_id=EXP_ID)
    run_dir = offline.run_dir
    prior = memory.load_evolution_tree(run_dir)
    assert prior[-1].status == NodeStatus.REVERTED and prior[-1].action == AgentDecision.ABANDON
    manifest = memory.load_manifest(run_dir)
    # A crash or stale checkpoint can point to the node before the abandonment decision.
    manifest.resume_from_node_id = prior[-1].node_id
    memory.save_manifest(run_dir, manifest)
    offline.script(codes=[factors.SCALED])

    graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    nodes = memory.load_evolution_tree(run_dir)
    assert nodes[:-1] == prior and nodes[-1].seed_id == format_seed_id(2)
    assert offline.role_calls("diagnostician").call_count == 2


@pytest.mark.parametrize("paused", [True, False], ids=["paused", "failed"])
def test_resume_circuit_breaker_restores_streak_only_after_pause(
    offline: OfflineRun, paused: bool
) -> None:
    config = offline.config(budget=1)
    config.evolution.max_critic_retries = 0
    offline.script(reviews=[CriticDecision.REJECT] * 4)
    error = KeyboardInterrupt() if paused else llm.LLMInvocationError("outage")
    offline.replies["researcher"] = iter([_hypothesis()] * 4 + [error])
    with pytest.raises(type(error)):
        graph.run_evolution_loop(config, exp_id=EXP_ID)

    count = 1 if paused else 5
    offline.script(reviews=[CriticDecision.REJECT] * count)
    with pytest.raises(RuntimeError, match="Circuit breaker tripped"):
        graph.run_evolution_loop(config, exp_id=EXP_ID, resume=True)

    nodes = memory.load_evolution_tree(offline.run_dir)
    assert [node.seed_id for node in nodes] == [format_seed_id(i) for i in range(1, 5 + count)]
    assert memory.load_manifest(offline.run_dir).status == "failed"
