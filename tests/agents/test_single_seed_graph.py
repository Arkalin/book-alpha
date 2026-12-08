"""Exercise the compiled graph with scripted role clients and offline services."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import Mock, call, create_autospec

import pytest
from pandas.testing import assert_series_equal

from bookalpha.agents.graph import build_evolution_graph
from bookalpha.agents.memory import (
    append_evolution_node,
    load_chapter_coverage,
    load_events,
    load_evolution_tree,
    load_experience_memory,
)
from bookalpha.agents.services import EvolutionServices
from bookalpha.agents.state import RuntimeContext, SeedGraphState, format_node_id, format_seed_id
from bookalpha.config import LLMConfig, load_experiment_config
from bookalpha.schemas import (
    AgentDecision,
    CreativeExtension,
    CriticDecision,
    CriticReview,
    DerivationType,
    DiagnosisReport,
    EventRecord,
    EvolutionNode,
    FactorFamily,
    GatePayload,
    GateSummary,
    HypothesisSpec,
    LibraryType,
    NodePayload,
    NodeStatus,
    RejectReasonCategory,
    RetrievalResult,
    RevisionExtension,
    RevisionPlan,
    SandboxReport,
    SourceClaim,
    SplitMode,
    Transferability,
)
from bookalpha.testing import factors, market, rag
from bookalpha.utils.diff import compute_code_diff
from bookalpha.utils.llm import LLMInvocationError, RoleLLMClient, ToolSpec, UsageCallback

pytest.importorskip("langgraph.graph")

ROOT = Path(__file__).resolve().parents[2]
SEED_ID = format_seed_id(1)
INITIAL: SeedGraphState = {"seed_index": 1, "seed_id": SEED_ID, "exploration_mode": "single_source"}


def _node_id(iteration: int = 0, *, critic: int = 0, coder: int = 0) -> str:
    return format_node_id(
        seed_index=1, iteration=iteration, critic_attempt=critic, coder_attempt=coder
    )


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
        name="pressure_reversal",
        factor_family=FactorFamily.REVERSAL,
        derivation_type=DerivationType.PROXY_ADAPTATION,
        source_claim=[_claim(0)],
        creative_extension=CreativeExtension(
            delta_from_source="Approximate order imbalance from closing price pressure.",
            economic_mechanism="Temporary price pressure may reverse.",
            formula_latex="close - vwap",
        ),
    )


def _review(decision: CriticDecision) -> CriticReview:
    return CriticReview(
        decision=decision,
        reject_reason_category=(
            RejectReasonCategory.NONE
            if decision == CriticDecision.APPROVE
            else RejectReasonCategory.PARAM_TWEAKING
        ),
        grounding_feedback="The source supports temporary price pressure.",
        extension_feedback="Change the economic mechanism.",
        actionable_suggestions=["Use a structural change."],
    )


def _plan(decision: AgentDecision = AgentDecision.REFINE) -> RevisionPlan:
    return RevisionPlan(
        decision=decision,
        base_node_id="untrusted-llm-base",
        attribution_summary="Scale price pressure by opening price.",
        derivation_type=DerivationType.STRUCTURAL_TWIST,
        source_claim=[_claim(1)],
        creative_extension=RevisionExtension(
            structural_changes="Scale the spread by price.", formula_latex="(close - vwap) / open"
        ),
    )


def _retrieve_idea(tools: Sequence[ToolSpec], *, view: str = "mechanism_card") -> None:
    for tool in tools:
        if tool.name == "search_alpha_ideas":
            tool.handler({"query": "price pressure", "view": view})
            return


@dataclass
class OfflineSeed:
    ctx: RuntimeContext
    clients: dict[str, Mock]
    role_trace: Mock
    evaluator: Mock
    sandbox: Mock
    market_loader: Mock
    alpha158_loader: Mock
    labeler: Mock
    evaluator_factory: Mock
    events: list[EventRecord]

    def script(
        self,
        *,
        code: Sequence[str] = (factors.SCALED,),
        reviews: Sequence[CriticDecision] = (CriticDecision.APPROVE,),
        research_attempts: int = 1,
        plans: Sequence[RevisionPlan | BaseException] = (),
    ) -> None:
        hypotheses = iter(_hypothesis() for _ in range(research_attempts))

        def research(*, tools: Sequence[ToolSpec], **kwargs: Any) -> HypothesisSpec:
            _retrieve_idea(tools)
            return next(hypotheses)

        self.clients["researcher"].complete_structured.side_effect = research
        responses = {
            "critic": [_review(decision) for decision in reviews],
            "diagnostician": list(plans),
        }
        for role, replies in responses.items():
            self.clients[role].complete_structured.side_effect = replies
        self.clients["coder"].complete_text.side_effect = list(code)

    def evaluations(self, *results: tuple[float, bool, Literal[1, -1]]) -> None:
        scripted: Iterator[tuple[float, bool, Literal[1, -1]]] = iter(results)
        evaluator = factors.FactorEvaluator(self.ctx.config)

        def override(*args: Any, **kwargs: Any) -> DiagnosisReport:
            report = evaluator.evaluate(*args, **kwargs)
            score, passed, sign = next(scripted)
            report.fitness.total_score = score
            report.gate.passed = passed
            report.gate.reasons = [] if passed else ["Scripted Valid gate failure"]
            report.signal_sign = sign
            report.sign_flipped = sign == -1
            return report

        self.evaluator.evaluate.side_effect = override

    def run(self, state: SeedGraphState = INITIAL) -> SeedGraphState:
        result: SeedGraphState = build_evolution_graph(self.ctx.config, context=self.ctx).invoke(
            state
        )
        return result

    def assert_artifacts(self) -> None:
        assert load_evolution_tree(self.ctx.run_dir) == self.ctx.nodes
        assert load_experience_memory(self.ctx.run_dir) == self.ctx.experiences
        assert load_chapter_coverage(self.ctx.run_dir) == self.ctx.coverage
        assert load_events(self.ctx.run_dir) == self.events


@pytest.fixture
def offline(tmp_path: Path) -> OfflineSeed:
    config = load_experiment_config(ROOT / "configs" / "ablations" / "full.yaml")
    config.base.paths.runs_dir = str(tmp_path / "runs")
    config.evolution.max_iter_per_seed = 3
    config.evolution.max_critic_retries = 1
    config.evolution.max_coder_retries = 1
    events: list[EventRecord] = []
    clients: dict[str, Mock] = {
        role: create_autospec(RoleLLMClient, instance=True, spec_set=True)
        for role in ("researcher", "critic", "coder", "diagnostician")
    }
    role_trace = Mock()
    for role, client in clients.items():
        role_trace.attach_mock(client, role)

    def client_factory(
        config: LLMConfig, *, role: str, on_usage: UsageCallback | None = None
    ) -> RoleLLMClient:
        return cast(RoleLLMClient, clients[role])

    market_loader = Mock(wraps=market.load_market_data)
    alpha158_loader = Mock(wraps=market.load_alpha158)
    labeler = Mock(wraps=market.load_forward_returns)
    sandbox = Mock(wraps=factors.execute_factor_in_sandbox)
    evaluator = Mock(wraps=factors.FactorEvaluator(config))
    evaluator_factory = Mock(return_value=evaluator)
    services = EvolutionServices(
        load_market_data=market_loader,
        load_alpha158=alpha158_loader,
        load_forward_returns=labeler,
        search_alpha_ideas=rag.search_alpha_ideas,
        search_remediation=rag.search_remediation,
        get_chapter_context=rag.get_chapter_context,
        execute_factor_in_sandbox=sandbox,
        evaluator_factory=evaluator_factory,
        llm_client_factory=client_factory,
    )
    df = market.load_market_data(config.base, mode=SplitMode.EVOLUTION)
    alpha158 = market.load_alpha158(config.base, mode=SplitMode.EVOLUTION)
    ctx = RuntimeContext(
        exp_id="exp1",
        run_dir=tmp_path / "exp1",
        config=config,
        services=services,
        df=df,
        labels=market.compute_forward_returns(df),
        alpha158_factors={column: alpha158[column] for column in alpha158},
        evaluator=evaluator,
        on_event=events.append,
    )
    return OfflineSeed(
        ctx,
        clients,
        role_trace,
        evaluator,
        sandbox,
        market_loader,
        alpha158_loader,
        labeler,
        evaluator_factory,
        events,
    )


def _decision_statuses(events: list[EventRecord]) -> list[NodeStatus]:
    return [
        event.payload.status
        for event in events
        if event.stage == "decision" and isinstance(event.payload, NodePayload)
    ]


def _role_order(offline: OfflineSeed) -> list[str]:
    return [entry[0].split(".")[0] for entry in offline.role_trace.mock_calls]


def _role_context(client: Mock, attempt: int) -> dict[str, Any]:
    prompt = client.complete_structured.call_args_list[attempt].kwargs["user_prompt"]
    context, _ = json.JSONDecoder().raw_decode(prompt)
    assert isinstance(context, dict)
    return context


@pytest.mark.parametrize("runtime_source", ["build", "invoke"])
def test_auto_accept_persists_and_streams_ordered_events(
    offline: OfflineSeed, runtime_source: str
) -> None:
    ctx = offline.ctx
    offline.script()
    offline.evaluations((0.137, True, -1))

    def on_event(event: EventRecord) -> None:
        assert load_events(ctx.run_dir) == [*offline.events, event]
        if event.stage == "decision":
            assert load_evolution_tree(ctx.run_dir)[-1].status == NodeStatus.ACCEPTED
        offline.events.append(event)

    ctx.on_event = None
    if runtime_source == "build":
        graph = build_evolution_graph(ctx.config, context=ctx, on_event=on_event)
        state = graph.invoke(INITIAL)
    else:
        graph = build_evolution_graph(ctx.config, on_event=on_event)
        state = graph.invoke(INITIAL, {"configurable": {"runtime_context": ctx}})
    (node,) = ctx.nodes
    assert node.node_id == _node_id()
    assert node.status == state["terminal_status"] == NodeStatus.ACCEPTED
    assert node.action == AgentDecision.ACCEPT
    assert node.rag_citations == ["Synthetic Notes, p. 1"]
    assert node.sandbox_report is not None and node.sandbox_report.passed
    assert node.diagnosis is not None and node.diagnosis.factor_id == node.node_id
    assert ctx.evaluated == state["seed_evaluated_delta"] == 1
    assert state["candidate_signal_accepted"]
    assert state["best_node_id"] == state["last_persisted_node_id"] == node.node_id
    assert state["best_fitness"] == pytest.approx(0.137)
    assert state["best_code"] == factors.SCALED
    serialized_state = json.dumps(state, default=lambda model: model.model_dump(mode="json"))
    assert json.loads(serialized_state)["active_node_id"] == node.node_id
    assert _role_order(offline) == ["researcher", "critic", "coder"]
    assert list(ctx.pool_factors) == [node.node_id]
    signal = ((ctx.df.close - ctx.df.vwap) / ctx.df.open).mul(-1).rename(node.node_id)
    assert_series_equal(ctx.pool_factors[node.node_id], signal)

    (experience,) = ctx.experiences
    assert (experience.node_id, experience.outcome) == (node.node_id, NodeStatus.ACCEPTED)
    assert experience.factor_family == FactorFamily.REVERSAL
    assert experience.revision_type == node.derivation_type.value
    assert experience.delta_fitness == pytest.approx(0.137)
    assert experience.decay_symptoms == node.diagnosis.decay_symptoms
    assert ctx.coverage is not None
    (chapter,) = ctx.coverage.entries
    assert (chapter.library_type, chapter.book, chapter.chapter) == (
        LibraryType.ALPHA_IDEA,
        "Synthetic Notes",
        "Pressure",
    )
    assert (chapter.explored_count, chapter.accepted_count, chapter.acceptance_rate) == (1, 1, 1.0)

    assert [
        (event.stage, event.role, event.event_type, event.payload) for event in offline.events
    ] == [
        (
            "hypothesis",
            "researcher",
            "node_status",
            NodePayload(status=NodeStatus.PENDING, evaluated=0),
        ),
        (
            "critic_review",
            "critic",
            "node_status",
            NodePayload(status=NodeStatus.APPROVED, evaluated=0),
        ),
        ("coding", "coder", "node_status", NodePayload(status=NodeStatus.APPROVED, evaluated=0)),
        ("sandbox", "coder", "node_status", NodePayload(status=NodeStatus.APPROVED, evaluated=0)),
        (
            "diagnosing",
            "diagnostics",
            "gate_evaluated",
            GatePayload(gate=GateSummary(passed=True, reasons=[])),
        ),
        (
            "decision",
            "diagnostics",
            "node_status",
            NodePayload(status=NodeStatus.ACCEPTED, evaluated=1),
        ),
    ]
    assert [event.event_id for event in offline.events] == [f"event-{n}" for n in range(1, 7)]
    assert state["last_event_id"] == "event-6"
    for event in offline.events:
        assert (event.exp_id, event.seed_id, event.node_id) == (ctx.exp_id, SEED_ID, node.node_id)
    offline.assert_artifacts()


@pytest.mark.parametrize("exhausted", [False, True])
def test_initial_critic_retries_persist_siblings(offline: OfflineSeed, exhausted: bool) -> None:
    offline.script(
        reviews=(
            CriticDecision.REJECT,
            CriticDecision.REJECT if exhausted else CriticDecision.APPROVE,
        ),
        research_attempts=2,
    )

    calls = iter((2, 1))

    def research(*, tools: Sequence[ToolSpec], **kwargs: Any) -> HypothesisSpec:
        for _ in range(next(calls)):
            _retrieve_idea(tools)
        return _hypothesis()

    offline.clients["researcher"].complete_structured.side_effect = research
    state = offline.run()
    first, second = offline.ctx.nodes
    terminal = NodeStatus.ABANDONED if exhausted else NodeStatus.ACCEPTED
    assert [node.status for node in (first, second)] == [NodeStatus.REJECTED, terminal]
    assert first.parent_id is second.parent_id is None
    assert (first.node_id, second.node_id) == (_node_id(), _node_id(critic=1))
    assert first.reject_reason_category == RejectReasonCategory.PARAM_TWEAKING
    assert first.critic_review == _review(CriticDecision.REJECT)
    assert first.rag_citations == ["Synthetic Notes, p. 1"]
    assert second.rag_citations == ["Synthetic Notes, p. 1"]
    assert _role_context(offline.clients["researcher"], 1)["prior_critic_feedback"] == [
        _review(CriticDecision.REJECT).model_dump(mode="json")
    ]
    expected_roles = ["researcher", "critic", "researcher", "critic"]
    assert _role_order(offline) == (expected_roles if exhausted else [*expected_roles, "coder"])
    assert state["terminal_status"] == terminal
    assert _decision_statuses(offline.events) == [NodeStatus.REJECTED, terminal]
    assert offline.ctx.evaluated == int(not exhausted)
    assert offline.ctx.coverage is not None
    (chapter,) = offline.ctx.coverage.entries
    assert (chapter.explored_count, chapter.accepted_count) == (2, int(not exhausted))
    assert first.action is None
    if exhausted:
        assert second.action == AgentDecision.ABANDON
        offline.evaluator.evaluate.assert_not_called()
    offline.assert_artifacts()


@pytest.mark.parametrize("invalid", ["no results", "raw chunk", "non-transferable"])
def test_single_source_rewrite_checks_only_cards_before_model_review(
    offline: OfflineSeed, invalid: str
) -> None:
    (valid,) = rag.search_alpha_ideas("price pressure")
    invalid_results: list[RetrievalResult]
    if invalid == "no results":
        invalid_results = []
    elif invalid == "raw chunk":
        invalid_results = rag.search_alpha_ideas("price pressure", view="raw_chunk")
    else:
        invalid_results = [
            valid.model_copy(update={"transferability": Transferability.NON_TRANSFERABLE})
        ]
    offline.ctx.services.search_alpha_ideas = Mock(side_effect=[invalid_results, [valid]])
    offline.script(research_attempts=2)

    state = offline.run()

    rejected, accepted = offline.ctx.nodes
    assert [rejected.status, accepted.status] == [NodeStatus.REJECTED, NodeStatus.ACCEPTED]
    assert rejected.critic_review is not None
    assert "single_source" in rejected.critic_review.grounding_feedback
    assert _role_context(offline.clients["researcher"], 1)["prior_critic_feedback"] == [
        rejected.critic_review.model_dump(mode="json")
    ]
    assert _role_order(offline) == ["researcher", "researcher", "critic", "coder"]
    assert offline.sandbox.call_count == offline.ctx.evaluated == 1
    assert state["seed_evaluated_delta"] == 1


def test_rewrite_cannot_reuse_mechanism_card_from_an_earlier_attempt(offline: OfflineSeed) -> None:
    attempts = iter((0, 1))
    hypothesis = _hypothesis()

    def research(*, tools: Sequence[ToolSpec], **kwargs: Any) -> HypothesisSpec:
        if next(attempts) == 0:
            _retrieve_idea(tools)
            return hypothesis.model_copy(update={"source_claim": hypothesis.source_claim * 2})
        return hypothesis

    offline.script()
    offline.clients["researcher"].complete_structured.side_effect = research

    state = offline.run()

    first, second = offline.ctx.nodes
    assert [first.status, second.status] == [NodeStatus.REJECTED, NodeStatus.ABANDONED]
    assert second.critic_review is not None
    assert "this attempt" in second.critic_review.grounding_feedback
    assert hypothesis.source_claim[0].chunk_id in offline.ctx.chunk_library_map
    assert _role_order(offline) == ["researcher", "researcher"]
    offline.sandbox.assert_not_called()
    assert state["seed_evaluated_delta"] == 0


@pytest.mark.parametrize("diversity", ["book", "family", "none"])
def test_cross_synthesis_checks_book_or_factor_family(offline: OfflineSeed, diversity: str) -> None:
    (original,) = rag.search_alpha_ideas("price pressure")
    other = original.model_copy(
        update={
            "chunk_id": "idea-2",
            "book": "Another Book" if diversity == "book" else original.book,
            "factor_family": (
                FactorFamily.MOMENTUM if diversity == "family" else original.factor_family
            ),
        }
    )
    offline.ctx.services.search_alpha_ideas = Mock(return_value=[original, other])
    original_context = rag.get_chapter_context(original.chunk_id)
    context = original_context.model_copy(
        update={
            "chunk_id": other.chunk_id,
            "book": other.book,
            "center_chunk": original_context.center_chunk.model_copy(
                update={
                    "chunk_id": other.chunk_id,
                    "book": other.book,
                    "factor_family": other.factor_family,
                }
            ),
        }
    )
    offline.ctx.services.get_chapter_context = Mock(side_effect=[original_context, context])
    hypothesis = _hypothesis()
    second_claim = hypothesis.source_claim[0].model_copy(
        update={"chunk_id": other.chunk_id, "book": other.book}
    )
    proposal = hypothesis.model_copy(
        update={"source_claim": [*hypothesis.source_claim, second_claim]}
    )

    def research(*, tools: Sequence[ToolSpec], **kwargs: Any) -> HypothesisSpec:
        _retrieve_idea(tools)
        return proposal

    offline.script()
    offline.clients["researcher"].complete_structured.side_effect = research
    state = offline.run({**INITIAL, "exploration_mode": "cross_synthesis"})
    assert state["terminal_status"] == (
        NodeStatus.ABANDONED if diversity == "none" else NodeStatus.ACCEPTED
    )
    assert state["seed_evaluated_delta"] == int(diversity != "none")
    assert _role_order(offline) == (
        ["researcher", "researcher"] if diversity == "none" else ["researcher", "critic", "coder"]
    )


@pytest.mark.parametrize("use_idea_rag", [False, True])
def test_original_seed_does_not_need_retrieval(offline: OfflineSeed, use_idea_rag: bool) -> None:
    offline.ctx.config.evolution.use_idea_rag = use_idea_rag
    offline.ctx.config.evolution.use_remediation_rag = False
    offline.ctx.services.search_alpha_ideas = Mock(side_effect=AssertionError("unexpected search"))
    proposal = _hypothesis().model_copy(
        update={"derivation_type": DerivationType.FIRST_PRINCIPLES, "source_claim": []}
    )
    offline.script()
    offline.clients["researcher"].complete_structured.side_effect = [proposal]

    mode = "first_principles" if use_idea_rag else "single_source"
    assert (
        offline.run({**INITIAL, "exploration_mode": mode})["terminal_status"] == NodeStatus.ACCEPTED
    )


@pytest.mark.parametrize("exhausted", [False, True])
def test_sandbox_repair_and_exhaustion(offline: OfflineSeed, exhausted: bool) -> None:
    second_code = factors.LOOKAHEAD if exhausted else factors.SCALED
    offline.script(code=(factors.LOOKAHEAD, second_code))
    state = offline.run()
    first, second = offline.ctx.nodes
    assert (first.node_id, second.node_id) == (_node_id(), _node_id(coder=1))
    assert first.parent_id is second.parent_id is None
    assert first.status == NodeStatus.SANDBOX_FAILED
    assert first.code == factors.LOOKAHEAD and first.diagnosis is None
    assert first.sandbox_report is not None and first.sandbox_report.error_type == "Lookahead"
    prompt = offline.clients["coder"].complete_text.call_args.kwargs["user_prompt"]
    assert "Sandbox feedback from attempt 1" in prompt and "Lookahead" in prompt
    first_prompt = offline.clients["coder"].complete_text.call_args_list[0].kwargs["user_prompt"]
    assert "Previous failed code" not in first_prompt
    assert json.loads(prompt.split("Previous failed code", 1)[1].split("\n", 1)[1]) == first.code
    terminal = NodeStatus.SANDBOX_FAILED if exhausted else NodeStatus.ACCEPTED
    assert second.status == state["terminal_status"] == terminal
    assert offline.ctx.evaluated == int(not exhausted)
    assert offline.evaluator.evaluate.call_count == int(not exhausted)
    assert _decision_statuses(offline.events) == [NodeStatus.SANDBOX_FAILED, terminal]
    failed_event = offline.events[4]
    assert failed_event.payload == NodePayload(status=NodeStatus.SANDBOX_FAILED, evaluated=0)
    offline.assert_artifacts()


@pytest.mark.parametrize("scenario", ["resumption", "peer-count", "citation"])
def test_critic_sends_event_proposal_back_for_grounded_dense_rewrite(
    offline: OfflineSeed,
    scenario: str,
) -> None:
    (card,) = rag.search_alpha_ideas("price pressure")
    old_context = rag.get_chapter_context(card.chunk_id)
    passage = "Price limits can temporarily slow price discovery."
    old_context = old_context.model_copy(
        update={
            "page": 168,
            "center_chunk": old_context.center_chunk.model_copy(
                update={"page": 168, "text": passage}
            ),
        }
    )
    card = card.model_copy(update={"page": 168})
    new_card = card.model_copy(update={"chunk_id": "dense-rewrite", "page": 169})
    new_context = old_context.model_copy(
        update={
            "chunk_id": new_card.chunk_id,
            "page": new_card.page,
            "center_chunk": old_context.center_chunk.model_copy(
                update={
                    "chunk_id": new_card.chunk_id,
                    "page": new_card.page,
                }
            ),
        }
    )
    seek = Mock(side_effect=[[card], [new_card]])
    lookup = Mock(side_effect=[old_context, new_context])
    offline.ctx.services.search_alpha_ideas = seek
    offline.ctx.services.get_chapter_context = lookup
    hypothesis = _hypothesis()
    claim = hypothesis.source_claim[0].model_copy(
        update={
            "page": card.page,
            "summary": "Price limits and suspensions slow discovery."
            if scenario == "citation"
            else passage,
        }
    )
    event_formula = "resumption after 1 to 5 suspended days, otherwise missing"
    if scenario != "resumption":
        event_formula = "resumption residual against a median of at least 10 other peers"
    old = hypothesis.model_copy(
        update={
            "source_claim": [claim],
            "creative_extension": hypothesis.creative_extension.model_copy(
                update={"formula_latex": event_formula}
            ),
        }
    )
    new = hypothesis.model_copy(
        update={
            "source_claim": [
                claim.model_copy(
                    update={
                        "chunk_id": new_card.chunk_id,
                        "page": new_card.page,
                        "summary": passage,
                    }
                )
            ],
            "creative_extension": hypothesis.creative_extension.model_copy(
                update={
                    "delta_from_source": "Use suspension only as an analogy for price pressure.",
                    "formula_latex": "close - vwap",
                }
            ),
        }
    )

    proposals = iter([old, new])

    def research(*, tools: Sequence[ToolSpec], **kwargs: Any) -> HypothesisSpec:
        _retrieve_idea(tools)
        return next(proposals)

    rejection = _review(CriticDecision.REJECT).model_copy(
        update={
            "reject_reason_category": RejectReasonCategory.CITATION_HALLUCINATION
            if scenario == "citation"
            else RejectReasonCategory.LOGIC_FLAW,
            "grounding_feedback": "Do not attribute suspensions to this passage."
            if scenario == "citation"
            else "The cited passage supports price discovery.",
            "extension_feedback": "Preserve the original meaning."
            if scenario == "citation"
            else f"Too sparse and requires an event loop: {event_formula}.",
            "actionable_suggestions": ["Rewrite with dense daily price pressure."],
        }
    )
    offline.script()
    offline.clients["researcher"].complete_structured.side_effect = research
    offline.clients["critic"].complete_structured.side_effect = [
        rejection,
        _review(CriticDecision.APPROVE),
    ]
    state = offline.run()
    first, rewritten = offline.ctx.nodes
    assert first.status == NodeStatus.REJECTED and first.critic_review == rejection
    assert first.code is None and first.diagnosis is None
    assert rewritten.critic_review.decision == CriticDecision.APPROVE
    assert state["seed_evaluated_delta"] == offline.ctx.evaluated == 1
    offline.evaluator.evaluate.assert_called_once()
    offline.sandbox.assert_called_once()
    assert seek.call_count == 2
    assert lookup.call_args_list == [
        call(card.chunk_id, window=1, include_raw_formula=True),
        call(new_card.chunk_id, window=1, include_raw_formula=True),
    ]
    assert _role_context(offline.clients["researcher"], 1)["prior_critic_feedback"] == [
        rejection.model_dump(mode="json")
    ]
    prompt = offline.clients["coder"].complete_text.call_args.kwargs["user_prompt"]
    assert event_formula not in prompt and new.model_dump_json(indent=2) in prompt
    assert "Previous failed code" not in prompt


def test_passed_sandbox_without_signal_is_retried(offline: OfflineSeed) -> None:
    offline.script(code=(factors.SPREAD, factors.SCALED))
    signal, success = factors.execute_factor_in_sandbox(factors.SCALED, offline.ctx.df)
    offline.sandbox.side_effect = [
        (None, SandboxReport(passed=True, runtime_seconds=0)),
        (signal, success),
    ]
    assert offline.run()["terminal_status"] == NodeStatus.ACCEPTED
    assert [node.status for node in offline.ctx.nodes] == [
        NodeStatus.SANDBOX_FAILED,
        NodeStatus.ACCEPTED,
    ]
    assert offline.ctx.evaluated == 1


def test_degraded_iteration_refines_from_best_node(offline: OfflineSeed) -> None:
    offline.script(
        code=(factors.SPREAD, factors.SCALED, factors.SPREAD),
        reviews=(CriticDecision.APPROVE,) * 3,
        plans=(_plan(), _plan()),
    )
    offline.evaluations((0.05, False, 1), (0.01, False, 1), (0.08, True, 1))
    state = offline.run()

    first, degraded, final = offline.ctx.nodes
    assert [node.status for node in (first, degraded, final)] == [
        NodeStatus.REFINED,
        NodeStatus.REVERTED,
        NodeStatus.ACCEPTED,
    ]
    assert (first.action, degraded.action, final.action) == (
        AgentDecision.REFINE,
        AgentDecision.REFINE,
        AgentDecision.ACCEPT,
    )
    assert degraded.base_node_id == degraded.parent_id == first.node_id
    assert final.parent_id == final.base_node_id == first.node_id
    assert final.reverted_from == degraded.node_id
    assert final.code_diff == ""
    assert degraded.code_diff == compute_code_diff(
        factors.SPREAD,
        factors.SCALED,
        fromfile=f"{first.node_id}.py",
        tofile=f"{degraded.node_id}.py",
    )
    assert [inv.kwargs["parent_code"] for inv in offline.sandbox.call_args_list] == [
        None,
        factors.SPREAD,
        factors.SPREAD,
    ]
    assert state["best_node_id"] == final.node_id
    assert state["seed_evaluated_delta"] == offline.ctx.evaluated == 3

    context = _role_context(offline.clients["diagnostician"], 1)
    assert context["reverted"]
    assert context["current_node"]["node_id"] == degraded.node_id
    assert context["best_node"]["node_id"] == first.node_id
    assert context["prior_critic_feedback"] == []
    prompt = offline.clients["diagnostician"].complete_structured.call_args.kwargs["user_prompt"]
    assert degraded.code_diff in prompt
    revisions = [event for event in offline.events if event.stage == "revision_plan"]
    assert [event.payload for event in revisions] == [
        NodePayload(status=NodeStatus.REFINED, evaluated=1),
        NodePayload(status=NodeStatus.REVERTED, evaluated=2),
    ]
    reverted_lesson, accepted_lesson = offline.ctx.experiences
    assert reverted_lesson.outcome == NodeStatus.REVERTED
    assert reverted_lesson.delta_fitness == pytest.approx(-0.04)
    assert accepted_lesson.delta_fitness == pytest.approx(0.03)
    assert first.diagnosis is not None
    assert accepted_lesson.decay_symptoms == first.diagnosis.decay_symptoms
    offline.assert_artifacts()


def test_revision_critic_retries_at_same_iteration_and_reset_feedback(offline: OfflineSeed) -> None:
    offline.script(
        code=(factors.SPREAD, factors.SPREAD, factors.SCALED),
        reviews=(
            CriticDecision.APPROVE,
            CriticDecision.REJECT,
            CriticDecision.APPROVE,
            CriticDecision.APPROVE,
        ),
        plans=(_plan(), _plan(), _plan()),
    )
    offline.evaluations((0.05, False, 1), (0.06, False, 1), (0.08, True, 1))
    state = offline.run()
    first, rejected, next_eval, final = offline.ctx.nodes
    assert [node.node_id for node in offline.ctx.nodes] == [
        _node_id(),
        _node_id(1),
        _node_id(1, critic=1),
        _node_id(2),
    ]
    assert rejected.status == NodeStatus.REJECTED
    assert rejected.parent_id == next_eval.parent_id == first.node_id
    assert final.base_node_id == next_eval.node_id
    assert state["critic_feedback_history"] == []
    assert _role_order(offline) == [
        "researcher",
        "critic",
        "coder",
        "diagnostician",
        "critic",
        "diagnostician",
        "critic",
        "coder",
        "diagnostician",
        "critic",
        "coder",
    ]
    client = offline.clients["diagnostician"]
    assert [_role_context(client, n)["prior_critic_feedback"] for n in range(3)] == [
        [],
        [_review(CriticDecision.REJECT).model_dump(mode="json")],
        [],
    ]
    assert [_role_context(client, n)["current_node"]["node_id"] for n in range(3)] == [
        first.node_id,
        first.node_id,
        next_eval.node_id,
    ]
    assert _decision_statuses(offline.events) == [
        NodeStatus.REFINED,
        NodeStatus.REJECTED,
        NodeStatus.REFINED,
        NodeStatus.ACCEPTED,
    ]
    offline.assert_artifacts()


@pytest.mark.parametrize(
    ("error", "degraded"),
    [(LLMInvocationError("diagnostician offline"), False), (KeyboardInterrupt(), True)],
)
def test_diagnostician_exception_keeps_durable_evaluation(
    offline: OfflineSeed, error: BaseException, degraded: bool
) -> None:
    count = 2 if degraded else 1
    offline.script(
        code=(factors.SPREAD, factors.SCALED)[:count],
        reviews=(CriticDecision.APPROVE,) * count,
        plans=(_plan(), error) if degraded else (error,),
    )
    results: list[tuple[float, bool, Literal[1, -1]]] = [(0.05, False, 1), (0.01, False, 1)]
    offline.evaluations(*results[:count])
    with pytest.raises(type(error)) as raised:
        offline.run()

    assert raised.value is error
    persisted = load_evolution_tree(offline.ctx.run_dir)
    node = persisted[-1]
    status = NodeStatus.REVERTED if degraded else NodeStatus.REFINED
    assert node.status == status and node.action == AgentDecision.REFINE
    assert offline.ctx.nodes[-1].node_id == node.node_id
    assert (
        sum(record.diagnosis is not None for record in persisted) == offline.ctx.evaluated == count
    )
    assert len({record.node_id for record in persisted}) == len(persisted)
    assert _decision_statuses(offline.events)[-1] == status
    offline.assert_artifacts()


@pytest.mark.parametrize("reverted", [False, True])
def test_mid_seed_resume_enters_diagnostician_from_persisted_nodes(
    offline: OfflineSeed, reverted: bool
) -> None:
    ctx = offline.ctx
    hypothesis = _hypothesis()
    signal, sandbox = factors.execute_factor_in_sandbox(factors.SPREAD, ctx.df)
    assert signal is not None and sandbox.passed
    diagnosis = factors.FactorEvaluator(ctx.config).evaluate(signal, ctx.df, ctx.labels)
    first = EvolutionNode(
        node_id=_node_id(),
        seed_id=SEED_ID,
        derivation_type=hypothesis.derivation_type,
        source_claim=hypothesis.source_claim,
        creative_extension=hypothesis.creative_extension,
        code=factors.SPREAD,
        sandbox_report=sandbox,
        diagnosis=diagnosis,
        fitness_score=0.05,
        action=AgentDecision.REFINE,
        status=NodeStatus.REFINED,
        created_at=datetime.now(UTC),
    )
    initial_nodes = [first]
    if reverted:
        initial_nodes.append(
            first.model_copy(
                update={
                    "node_id": _node_id(1),
                    "iteration": 1,
                    "parent_id": first.node_id,
                    "base_node_id": first.node_id,
                    "code": factors.SCALED,
                    "fitness_score": 0.01,
                    "status": NodeStatus.REVERTED,
                }
            )
        )
    for node in initial_nodes:
        append_evolution_node(ctx.run_dir, node)
    ctx.nodes = load_evolution_tree(ctx.run_dir)
    ctx.evaluated = len(ctx.nodes)
    offline.script(research_attempts=0, plans=(_plan(),))

    state = offline.run(
        {
            **INITIAL,
            "resume_mid_seed": True,
            "iteration": initial_nodes[-1].iteration,
            "factor_family": hypothesis.factor_family,
        }
    )

    assert _role_order(offline) == ["diagnostician", "critic", "coder"]
    assert offline.events[0].stage == "revision_plan"
    assert state["terminal_status"] == NodeStatus.ACCEPTED
    assert state["resume_mid_seed"] is False
    assert state["seed_evaluated_delta"] == 1
    assert ctx.evaluated == len(initial_nodes) + 1
    assert ctx.nodes[:-1] == initial_nodes
    assert ctx.nodes[-1].node_id == _node_id(len(initial_nodes))
    assert ctx.nodes[-1].parent_id == ctx.nodes[-1].base_node_id == first.node_id
    assert ctx.nodes[-1].reverted_from == (_node_id(1) if reverted else None)
    offline.assert_artifacts()


@pytest.mark.parametrize(
    "prior_attempt",
    ["exact", "seed", "critic", "iteration", "retry", "status", "code", "report"],
)
def test_resumed_coder_uses_only_exact_failed_child_and_keeps_revert_parent(
    offline: OfflineSeed,
    sample_diagnosis_report: DiagnosisReport,
    prior_attempt: str,
) -> None:
    ctx = offline.ctx
    hypothesis = _hypothesis()
    best = EvolutionNode(
        node_id=_node_id(),
        seed_id=SEED_ID,
        derivation_type=hypothesis.derivation_type,
        creative_extension=hypothesis.creative_extension,
        code=factors.SPREAD,
        diagnosis=sample_diagnosis_report,
        fitness_score=0.05,
        action=AgentDecision.REFINE,
        status=NodeStatus.REFINED,
    )
    degraded = best.model_copy(
        update={
            "node_id": _node_id(1),
            "iteration": 1,
            "status": NodeStatus.REVERTED,
            "code": factors.SCALED,
            "fitness_score": 0.01,
        }
    )
    failed = EvolutionNode(
        node_id=format_node_id(
            seed_index=2 if prior_attempt == "seed" else 1,
            iteration=1 if prior_attempt == "iteration" else 2,
            critic_attempt=0 if prior_attempt == "critic" else 1,
            coder_attempt=2 if prior_attempt == "retry" else 0,
        ),
        seed_id=format_seed_id(2) if prior_attempt == "seed" else SEED_ID,
        iteration=1 if prior_attempt == "iteration" else 2,
        derivation_type=hypothesis.derivation_type,
        creative_extension=hypothesis.creative_extension,
        status=NodeStatus.REJECTED if prior_attempt == "status" else NodeStatus.SANDBOX_FAILED,
        code=None if prior_attempt == "code" else factors.LOOKAHEAD,
        sandbox_report=None
        if prior_attempt == "report"
        else SandboxReport(
            passed=False,
            runtime_seconds=0,
            error_type="AST",
            error_message="Persisted failure",
        ),
    )
    for node in (best, degraded, failed):
        append_evolution_node(ctx.run_dir, node)
    ctx.nodes = load_evolution_tree(ctx.run_dir)
    ctx.evaluated = 2
    offline.script(research_attempts=0, plans=(_plan(),))
    state = offline.run(
        {
            **INITIAL,
            "iteration": 2,
            "critic_attempt": 1,
            "coder_attempt": 1,
            "resume_mid_seed": True,
            "current_node_id": degraded.node_id,
            "best_node_id": best.node_id,
            "code": "# Stale state code\n" + factors.LOOKAHEAD,
            "seed_nodes": [best, degraded],
        }
    )
    prompt = offline.clients["coder"].complete_text.call_args.kwargs["user_prompt"]
    assert f"Parent code\n{best.code}" in prompt and "Stale state code" not in prompt
    if prior_attempt == "exact":
        assert "Persisted failure" in prompt
        assert json.loads(prompt.split("Previous failed code", 1)[1].split("\n", 1)[1]) == (
            factors.LOOKAHEAD
        )
    else:
        assert "Previous failed code" not in prompt and "Persisted failure" not in prompt
    assert state["terminal_status"] == NodeStatus.ACCEPTED
    node = ctx.nodes[-1]
    assert node.node_id == _node_id(2, critic=1, coder=1)
    assert node.parent_id == node.base_node_id == best.node_id
    assert node.reverted_from == degraded.node_id
    assert node.code_diff == compute_code_diff(
        factors.SPREAD,
        factors.SCALED,
        fromfile=f"{best.node_id}.py",
        tofile=f"{node.node_id}.py",
    )
    assert offline.sandbox.call_args.kwargs["parent_code"] == factors.SPREAD


@pytest.mark.parametrize("limit", ["iteration", "budget", "diagnostician", "illegal_accept"])
def test_failing_gate_abandons_with_a_single_evaluation(offline: OfflineSeed, limit: str) -> None:
    evolution = offline.ctx.config.evolution
    plans: tuple[RevisionPlan, ...] = ()
    if limit == "iteration":
        evolution.max_iter_per_seed = 1
    elif limit == "budget":
        evolution.budget = 1
    else:
        plans = (
            _plan(AgentDecision.ABANDON if limit == "diagnostician" else AgentDecision.ACCEPT),
        )
    offline.script(code=(factors.SPREAD,), plans=plans)
    state = offline.run()

    (node,) = offline.ctx.nodes
    (experience,) = offline.ctx.experiences
    assert node.status == state["terminal_status"] == experience.outcome == NodeStatus.ABANDONED
    assert node.action == AgentDecision.ABANDON
    assert node.diagnosis is not None and not node.diagnosis.gate.passed
    assert offline.ctx.evaluated == state["seed_evaluated_delta"] == 1
    assert not state["candidate_signal_accepted"]
    assert offline.ctx.pool_factors == {}
    assert _role_order(offline) == [
        "researcher",
        "critic",
        "coder",
        *(["diagnostician"] if plans else []),
    ]
    assert _decision_statuses(offline.events) == [
        *([NodeStatus.REFINED] if plans else []),
        NodeStatus.ABANDONED,
    ]
    offline.assert_artifacts()


@pytest.mark.parametrize("limit", ["iteration", "budget"])
def test_terminal_degradation_is_still_a_revert(offline: OfflineSeed, limit: str) -> None:
    evolution = offline.ctx.config.evolution
    if limit == "iteration":
        evolution.max_iter_per_seed = 2
    else:
        evolution.budget = 2
    offline.script(
        code=(factors.SPREAD, factors.SCALED),
        reviews=(CriticDecision.APPROVE, CriticDecision.APPROVE),
        plans=(_plan(),),
    )
    offline.evaluations((0.5, False, 1), (0.25, False, 1))

    state = offline.run()

    best, reverted = offline.ctx.nodes
    assert reverted.status == NodeStatus.REVERTED and reverted.action == AgentDecision.ABANDON
    assert state["best_node_id"] == best.node_id
    assert (
        state["terminal_status"] == _decision_statuses(offline.events)[-1] == NodeStatus.ABANDONED
    )
    assert offline.ctx.experiences[-1].outcome == NodeStatus.REVERTED
    assert offline.ctx.evaluated == 2
    offline.assert_artifacts()


def test_diagnostician_abandons_reverted_node_without_duplicating_its_lesson(
    offline: OfflineSeed,
) -> None:
    offline.script(
        code=(factors.SPREAD, factors.SCALED),
        reviews=(CriticDecision.APPROVE, CriticDecision.APPROVE, CriticDecision.REJECT),
        plans=(_plan(), _plan(), _plan(AgentDecision.ABANDON)),
    )
    offline.evaluations((0.05, False, 1), (0.01, False, 1))

    state = offline.run()

    _, reverted, rejected = offline.ctx.nodes
    assert reverted.status == NodeStatus.REVERTED and reverted.action == AgentDecision.ABANDON
    assert rejected.status == NodeStatus.REJECTED
    assert state["terminal_status"] == NodeStatus.ABANDONED
    assert state["seed_evaluated_delta"] == offline.ctx.evaluated == 2
    assert len({node.node_id for node in offline.ctx.nodes}) == 3
    (entry,) = offline.ctx.experiences
    assert entry.node_id == reverted.node_id and entry.outcome == NodeStatus.REVERTED
    assert _decision_statuses(offline.events)[-1] == NodeStatus.ABANDONED
    offline.assert_artifacts()


@pytest.mark.parametrize("mode", ["default", "override", "persist"])
def test_standalone_lazily_loads_evolution_data_and_streams(
    offline: OfflineSeed, tmp_path: Path, mode: str
) -> None:
    config = offline.ctx.config
    offline.script()
    graph = build_evolution_graph(
        config, services=offline.ctx.services, on_event=offline.events.append
    )
    offline.market_loader.assert_not_called()
    offline.alpha158_loader.assert_not_called()
    offline.labeler.assert_not_called()
    offline.evaluator_factory.assert_not_called()

    if mode == "default":
        state = graph.invoke(INITIAL)
        exp_id = "live-demo"
        run_dir = Path(config.base.paths.runs_dir) / exp_id
    else:
        exp_id = "demo"
        run_dir = tmp_path / "demo"
        state = graph.invoke(
            INITIAL,
            {
                "configurable": {
                    "exp_id": exp_id,
                    "run_dir": run_dir,
                    "persist_artifacts": mode == "persist",
                }
            },
        )

    assert state["terminal_status"] == NodeStatus.ACCEPTED
    assert state["seed_evaluated_delta"] == 1
    assert offline.market_loader.call_args == call(config.base, mode=SplitMode.EVOLUTION)
    assert offline.alpha158_loader.call_args == call(config.base, mode=SplitMode.EVOLUTION)
    assert offline.evaluator_factory.call_args == call(config, mode=SplitMode.EVOLUTION)
    for service in (
        offline.market_loader,
        offline.alpha158_loader,
        offline.labeler,
        offline.evaluator_factory,
    ):
        assert service.call_count == 1
    offline.labeler.assert_called_once_with(
        config.base,
        mode=SplitMode.EVOLUTION,
        horizons=config.base.labels.diagnostic_horizons,
        market=offline.sandbox.call_args.args[1],
    )
    assert [event.stage for event in offline.events] == [
        "hypothesis",
        "critic_review",
        "coding",
        "sandbox",
        "diagnosing",
        "decision",
    ]
    assert {event.exp_id for event in offline.events} == {exp_id}
    if mode == "persist":
        assert load_events(run_dir) == offline.events
        assert load_evolution_tree(run_dir) == state["seed_nodes"]
        assert len(load_experience_memory(run_dir)) == 1
        assert load_chapter_coverage(run_dir) is not None
    else:
        assert not run_dir.exists()


def test_graph_with_config_only_resolves_default_services_lazily(
    offline: OfflineSeed, monkeypatch: pytest.MonkeyPatch
) -> None:
    offline.script()
    factory = Mock(return_value=offline.ctx.services)
    monkeypatch.setattr("bookalpha.agents.graph.default_evolution_services", factory)
    graph = build_evolution_graph(offline.ctx.config)
    factory.assert_not_called()

    assert graph.invoke(INITIAL)["terminal_status"] == NodeStatus.ACCEPTED
    factory.assert_called_once_with(offline.ctx.config)
