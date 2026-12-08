"""Exercise the experiment driver with offline data and scripted role responses."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import repeat
from pathlib import Path
from typing import Literal, cast
from unittest.mock import Mock, create_autospec

import pandas as pd
import pytest
import yaml
from pandas.testing import assert_series_equal

from bookalpha.agents import graph, memory
from bookalpha.agents.state import format_seed_id, schedule_exploration_mode_for_seed
from bookalpha.config import ExperimentConfig, LLMConfig, load_experiment_config
from bookalpha.data import loader
from bookalpha.diagnostics import engine
from bookalpha.rag import tools
from bookalpha.sandbox import runner
from bookalpha.schemas import (
    AgentDecision,
    CreativeExtension,
    CriticDecision,
    CriticReview,
    DerivationType,
    DiagnosisReport,
    EventRecord,
    FactorFamily,
    HypothesisSpec,
    NodeStatus,
    RejectReasonCategory,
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

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("researcher", "critic", "coder", "diagnostician")
EXP_ID = "experiment"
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
            {"base.paths.runs_dir": str(self.runs_dir), "evolution.budget": budget},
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


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OfflineRun:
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
        labeler=Mock(wraps=market.compute_forward_returns),
        sandbox=Mock(wraps=factors.execute_factor_in_sandbox),
        idea_search=Mock(wraps=rag.search_alpha_ideas),
        remediation_search=Mock(wraps=rag.search_remediation),
        chapter_lookup=Mock(wraps=rag.get_chapter_context),
        client_factory=Mock(side_effect=client_factory),
        evaluator_factory=Mock(side_effect=ScriptedEvaluator),
    )
    monkeypatch.setattr(loader, "load_market_data", run.market_loader)
    monkeypatch.setattr(loader, "load_alpha158", run.alpha_loader)
    monkeypatch.setattr(loader, "compute_forward_returns", run.labeler)
    monkeypatch.setattr(runner, "execute_factor_in_sandbox", run.sandbox)
    monkeypatch.setattr(engine, "FactorEvaluator", run.evaluator_factory)
    monkeypatch.setattr(tools, "search_alpha_ideas", run.idea_search)
    monkeypatch.setattr(tools, "search_remediation", run.remediation_search)
    monkeypatch.setattr(tools, "get_chapter_context", run.chapter_lookup)
    monkeypatch.setattr(llm, "create_llm_client", run.client_factory)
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
    offline.labeler.assert_called_once()
    assert offline.labeler.call_args.kwargs == {
        "horizons": config.base.labels.diagnostic_horizons,
        "valid_end_date": config.base.splits.valid.end_date,
    }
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
    assert offline.chapter_lookup.call_count == 2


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
    with pytest.raises(ValueError, match="exp_id"):
        graph.run_evolution_loop(offline.config(), exp_id=exp_id)
    offline.market_loader.assert_not_called()
    assert list(offline.runs_dir.parent.iterdir()) == []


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
            node.iteration == 0 for node in nodes
        )
        checkpoints.append(manifest)
        return memory.save_manifest(run_dir, manifest)

    build = Mock(wraps=graph.build_evolution_graph)
    monkeypatch.setattr(graph, "build_evolution_graph", build)
    monkeypatch.setattr(graph, "save_manifest", inspect_checkpoint)

    services = graph.default_evolution_services()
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


def test_fault_before_persisting_a_diagnosed_node_keeps_budget_in_sync(offline: OfflineRun) -> None:
    config = offline.config(budget=1)
    offline.script(codes=[factors.SCALED])
    error = RuntimeError("event consumer failed during diagnosis")

    def on_event(event: EventRecord) -> None:
        if event.stage == "diagnosing":
            raise error

    with pytest.raises(RuntimeError) as raised:
        graph._run_evolution_loop(config, exp_id=EXP_ID, on_event=on_event)

    assert raised.value is error
    assert memory.load_evolution_tree(offline.run_dir) == []
    assert offline.reports
    assert _terminal_checkpoint(offline.run_dir, "failed", evaluated=0).resume_from_node_id is None
    assert load_usage_summary(offline.run_dir / "usage.json").total_requests == 3
