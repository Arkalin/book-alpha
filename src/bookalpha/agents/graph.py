"""Build the single-seed evolution graph and expose the experiment driver."""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import chain, groupby
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from typing import TYPE_CHECKING, Any, Literal, cast

from bookalpha.config import load_experiment_config, save_config_snapshot
from bookalpha.schemas import (
    AgentDecision,
    CriticDecision,
    EvolutionNode,
    ExperienceEntry,
    FactorFamily,
    GatePayload,
    GateSummary,
    HypothesisSpec,
    NodePayload,
    NodeStatus,
    RevisionPlan,
    RunManifest,
    RunPayload,
    SplitMode,
)
from bookalpha.utils.diff import compute_code_diff
from bookalpha.utils.usage import load_usage_summary, save_usage_summary

from .memory import (
    aggregate_chapter_coverage,
    append_evolution_node,
    append_experience_entry,
    load_chapter_coverage,
    load_chunk_libraries,
    load_events,
    load_evolution_tree,
    load_experience_memory,
    load_manifest,
    record_chapter_coverage,
    save_chunk_libraries,
    save_manifest,
    update_chapter_coverage,
)
from .prompts import snapshot_prompts
from .roles import review_seed_evidence, run_coder, run_critic, run_diagnostician, run_researcher
from .services import EvolutionServices, default_evolution_services
from .state import (
    EventCallback,
    RuntimeContext,
    SeedGraphState,
    format_node_id,
    format_seed_id,
    parse_event_seq,
    parse_seed_index,
    schedule_exploration_mode_for_seed,
)

if TYPE_CHECKING:
    import pandas as pd

    from bookalpha.config import ExperimentConfig
    from bookalpha.schemas import (
        CriticReview,
        DiagnosisReport,
        EventRecord,
        RetrievalResult,
        SandboxReport,
    )


def _load_runtime_context(
    config: ExperimentConfig,
    services: EvolutionServices,
    *,
    exp_id: str,
    run_dir: Path,
    on_event: EventCallback | None,
) -> RuntimeContext:
    base = config.base
    mode = SplitMode.EVOLUTION
    df = services.load_market_data(base, mode=mode)
    alpha158 = services.load_alpha158(base, mode=mode)
    if not df.index.equals(alpha158.index):
        raise ValueError("Market data and Alpha158 indexes are misaligned")
    labels = services.load_forward_returns(
        base, mode=mode, horizons=base.labels.diagnostic_horizons, market=df
    )
    if any(not df.index.equals(label.index) for label in labels.values()):
        raise ValueError("Market data and forward return indexes are misaligned")
    diagnostic_frame = None
    if services.load_diagnostic_context is not None:
        aux = services.load_diagnostic_context(base, df)
        if not df.index.equals(aux.index):
            raise ValueError("Diagnostic context is not aligned with factor inputs")
        diagnostic_frame = df.join(aux)
        diagnostic_frame.attrs = df.attrs.copy()
    return RuntimeContext(
        exp_id=exp_id,
        run_dir=run_dir,
        config=config,
        services=services,
        df=df,
        labels=labels,
        alpha158_factors={column: alpha158[column] for column in alpha158},
        evaluator=services.evaluator_factory(config, mode=mode),
        diagnostic_frame=diagnostic_frame,
        on_event=on_event,
    )


def _seed_index(state: SeedGraphState) -> int:
    return state.get("seed_index", parse_seed_index(state.get("seed_id", "")) or 1)


def _proposal(state: SeedGraphState) -> HypothesisSpec | RevisionPlan:
    proposal = (
        state.get("hypothesis") if state.get("iteration", 0) == 0 else state.get("revision_plan")
    )
    assert proposal is not None
    return proposal


def _citations(citations: list[str], proposal: HypothesisSpec | RevisionPlan) -> list[str]:
    return list(dict.fromkeys(citations or [claim.chunk_id for claim in proposal.source_claim]))


def _fitness(node: EvolutionNode) -> float:
    if node.fitness_score is not None:
        return node.fitness_score
    assert node.diagnosis is not None
    return node.diagnosis.fitness.total_score


def _closes_seed(node: EvolutionNode) -> bool:
    return node.action == AgentDecision.ABANDON or node.status in (
        NodeStatus.ACCEPTED,
        NodeStatus.ABANDONED,
    )


def _decision_status(node: EvolutionNode) -> NodeStatus:
    return NodeStatus.ABANDONED if node.action == AgentDecision.ABANDON else node.status


def _gate_payload(report: DiagnosisReport) -> GatePayload:
    return GatePayload(
        gate=GateSummary(passed=report.gate.passed, reasons=list(report.gate.reasons))
    )


def _replace_persisted_node(run_dir: Path, replacement: EvolutionNode) -> None:
    nodes = load_evolution_tree(run_dir)
    if not any(node.node_id == replacement.node_id for node in nodes):
        raise ValueError(f"Cannot update missing evolution node {replacement.node_id!r}")
    path: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, delete=False) as stream:
            path = Path(stream.name)
            for node in nodes:
                record = replacement if node.node_id == replacement.node_id else node
                stream.write(record.model_dump_json() + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        path.replace(run_dir / "evolution_tree.jsonl")
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def _record_node_coverage(ctx: RuntimeContext, node: EvolutionNode) -> None:
    assert ctx.coverage is not None
    chapters = aggregate_chapter_coverage(
        ctx.exp_id,
        [node],
        chunk_library_map=ctx.chunk_library_map,
        authoritative_libraries=ctx.services.chunk_libraries is not None,
    )
    for chapter in chapters.entries:
        record_chapter_coverage(
            ctx.coverage,
            library_type=chapter.library_type,
            book=chapter.book,
            chapter=chapter.chapter,
            accepted=node.status == NodeStatus.ACCEPTED,
        )


@dataclass
class _SeedRun:
    state: SeedGraphState
    ctx: RuntimeContext
    persist: bool
    on_event: EventCallback | None

    @property
    def seed_id(self) -> str:
        return self.state.get("seed_id", format_seed_id(_seed_index(self.state)))

    def emit(
        self,
        stage: str,
        role: str,
        node_id: str,
        payload: NodeStatus | GatePayload,
        *,
        message: str = "",
    ) -> str:
        event = self.ctx.emit_event(
            stage=stage,
            role=role,
            seed_id=self.seed_id,
            node_id=node_id,
            message=message,
            payload=(
                NodePayload(status=payload, evaluated=self.ctx.evaluated)
                if isinstance(payload, NodeStatus)
                else payload
            ),
            persist=self.persist,
        )
        if self.on_event is not None and self.on_event != self.ctx.on_event:
            self.on_event(event)
        return event.event_id

    def history(self) -> list[EvolutionNode]:
        seed_id = self.seed_id
        return list(
            {
                node.node_id: node
                for node in chain(self.ctx.nodes, self.state.get("seed_nodes", []))
                if node.seed_id == seed_id
            }.values()
        )

    def find_node(self, node_id: str | None) -> EvolutionNode | None:
        if node_id is None:
            return None
        nodes = chain(reversed(self.state.get("seed_nodes", [])), reversed(self.ctx.nodes))
        return next((node for node in nodes if node.node_id == node_id), None)

    def parent_code(self) -> str | None:
        if self.state.get("iteration", 0) == 0:
            return None
        base = self.find_node(self.state.get("base_node_id"))
        if base is not None and base.code is not None:
            return base.code
        return self.state.get("best_code")

    def make_node(
        self,
        *,
        status: NodeStatus,
        action: AgentDecision | None = None,
        critic_review: CriticReview | None = None,
        sandbox_report: SandboxReport | None = None,
        diagnosis: DiagnosisReport | None = None,
    ) -> EvolutionNode:
        state = self.state
        proposal = _proposal(state)
        node_id = state.get("active_node_id")
        extension = proposal.creative_extension
        review = critic_review or state.get("critic_review")
        assert node_id is not None and extension is not None and review is not None
        return EvolutionNode(
            node_id=node_id,
            seed_id=self.seed_id,
            parent_id=state.get("parent_id"),
            base_node_id=state.get("base_node_id"),
            iteration=state.get("iteration", 0),
            action=action,
            reverted_from=state.get("reverted_from"),
            derivation_type=proposal.derivation_type,
            source_claim=list(proposal.source_claim),
            creative_extension=extension,
            critic_review=review,
            reject_reason_category=review.reject_reason_category,
            rag_citations=list(state.get("rag_citations", [])),
            code=state.get("code") if sandbox_report is not None else None,
            code_diff=state.get("code_diff") if sandbox_report is not None else None,
            sandbox_report=sandbox_report,
            diagnosis=diagnosis,
            novelty_metrics=diagnosis.novelty if diagnosis is not None else None,
            fitness_score=diagnosis.fitness.total_score if diagnosis is not None else None,
            status=status,
            created_at=datetime.now(UTC),
        )

    def persist_node(
        self, node: EvolutionNode, *, accepted_signal: pd.Series | None = None
    ) -> SeedGraphState:
        history = self.history()
        if self.persist:
            cited_libraries = {
                claim.chunk_id: self.ctx.chunk_library_map[claim.chunk_id]
                for claim in node.source_claim
                if claim.chunk_id in self.ctx.chunk_library_map
            }
            if cited_libraries:
                saved_libraries = load_chunk_libraries(self.ctx.run_dir)
                if not cited_libraries.items() <= saved_libraries.items():
                    saved_libraries.update(cited_libraries)
                    save_chunk_libraries(self.ctx.run_dir, saved_libraries)
            append_evolution_node(self.ctx.run_dir, node)
        self.ctx.nodes.append(node)
        # Count the evaluation only after its node is available for recovery.
        if node.diagnosis is not None:
            self.ctx.evaluated += 1
        if accepted_signal is not None:
            self.ctx.pool_factors[node.node_id] = accepted_signal

        _record_node_coverage(self.ctx, node)
        if self.persist:
            assert self.ctx.coverage is not None
            update_chapter_coverage(self.ctx.run_dir, self.ctx.coverage)
        return {"seed_nodes": [*history, node], "last_persisted_node_id": node.node_id}

    def record_experience(self, node: EvolutionNode, *, lesson: str | None = None) -> None:
        if any(entry.node_id == node.node_id for entry in self.ctx.experiences):
            return
        diagnosis = node.diagnosis
        assert diagnosis is not None
        base = self.find_node(node.base_node_id)
        base_diagnosis = base.diagnosis if base is not None else None
        hypothesis = self.state.get("hypothesis")
        family = self.state.get("factor_family") or (
            hypothesis.factor_family if hypothesis is not None else FactorFamily.STRUCTURE
        )
        if not lesson:
            if self.ctx.config.evolution.use_6d_diagnosis:
                lesson = diagnosis.summary or " ".join(diagnosis.gate.reasons)
            else:
                lesson = (
                    f"outcome={node.status.value}; valid_rank_ic={diagnosis.valid.rank_ic:.4f}; "
                    f"valid_rank_icir={diagnosis.valid.rank_icir:.4f}; fitness={_fitness(node):.4f}"
                )
        entry = ExperienceEntry(
            entry_id=f"lesson-{node.node_id}",
            exp_id=self.ctx.exp_id,
            node_id=node.node_id,
            factor_family=family,
            decay_symptoms=list((base_diagnosis or diagnosis).decay_symptoms),
            revision_type=node.derivation_type.value,
            derivation_type=node.derivation_type,
            delta_fitness=_fitness(node) - (_fitness(base) if base is not None else 0.0),
            outcome=node.status,
            lesson=lesson,
            created_at=datetime.now(UTC),
        )
        if self.persist:
            append_experience_entry(self.ctx.run_dir, entry)
        self.ctx.experiences.append(entry)

    def finalize_evaluation(
        self,
        node: EvolutionNode,
        *,
        accepted_signal: pd.Series | None = None,
    ) -> SeedGraphState:
        update = self.persist_node(node, accepted_signal=accepted_signal)
        if node.action != AgentDecision.REFINE:
            self.record_experience(node)
        # A gate callback can interrupt the run. Publish only after the evaluation is durable.
        assert node.diagnosis is not None
        self.emit("diagnosing", "diagnostics", node.node_id, _gate_payload(node.diagnosis))
        update["last_event_id"] = self.emit(
            "decision", "diagnostics", node.node_id, _decision_status(node)
        )
        return update

    def abandon_evaluation(self, node: EvolutionNode, *, lesson: str) -> SeedGraphState:
        status = NodeStatus.REVERTED if node.status == NodeStatus.REVERTED else NodeStatus.ABANDONED
        abandoned = node.model_copy(update={"action": AgentDecision.ABANDON, "status": status})
        history = self.history()
        if self.persist:
            _replace_persisted_node(self.ctx.run_dir, abandoned)
        self.ctx.nodes[:] = [
            abandoned if item.node_id == node.node_id else item for item in self.ctx.nodes
        ]
        self.record_experience(abandoned, lesson=lesson)
        return {
            "seed_nodes": [abandoned if item.node_id == node.node_id else item for item in history],
            "terminal_status": NodeStatus.ABANDONED,
            "last_event_id": self.emit(
                "decision", "diagnostician", node.node_id, NodeStatus.ABANDONED
            ),
        }


def build_evolution_graph(
    config: ExperimentConfig,
    *,
    services: EvolutionServices | None = None,
    on_event: EventCallback | None = None,
    context: RuntimeContext | None = None,
) -> Any:
    """Compile one seed's lifecycle, with runtime handles outside its serializable state.

    A runtime context can be shared by sequential invocations in the same experiment.
    """
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph import END, START, StateGraph

    experiment = config
    evolution = config.evolution
    end = cast(Literal["__end__"], END)
    standalone_contexts: dict[tuple[str, Path], RuntimeContext] = {}
    sandbox_signals: dict[tuple[int, str], pd.Series] = {}

    def bind(state: SeedGraphState, config: RunnableConfig) -> _SeedRun:
        options = config.get("configurable", {})
        ctx: RuntimeContext | None = options.get("runtime_context") or context
        persist = bool(options.get("persist_artifacts", ctx is not None))
        if ctx is None:
            exp_id = options.get("exp_id", "live-demo")
            run_dir = Path(options.get("run_dir", Path(experiment.base.paths.runs_dir) / exp_id))
            key = (exp_id, run_dir)
            if key not in standalone_contexts:
                standalone_contexts[key] = _load_runtime_context(
                    experiment,
                    services or default_evolution_services(experiment),
                    exp_id=exp_id,
                    run_dir=run_dir,
                    on_event=on_event,
                )
            ctx = standalone_contexts[key]
        return _SeedRun(state, ctx, persist, on_event)

    def route_entry(state: SeedGraphState) -> Literal["researcher", "diagnostician"]:
        return "diagnostician" if state.get("resume_mid_seed") else "researcher"

    def researcher(state: SeedGraphState, config: RunnableConfig) -> SeedGraphState:
        run = bind(state, config)
        ctx = run.ctx
        seed_index = _seed_index(state)
        mode = state.get("exploration_mode")
        if mode is None:
            mode = schedule_exploration_mode_for_seed(
                seed_index,
                evolution.exploration_quotas,
                random_seed=experiment.base.random_seed,
                use_idea_rag=evolution.use_idea_rag,
            )
        node_id = format_node_id(
            seed_index=seed_index, iteration=0, critic_attempt=state.get("critic_attempt", 0)
        )
        citations: list[str] = []
        mechanism_cards: dict[str, RetrievalResult] = {}
        hypothesis = run_researcher(
            client=ctx.get_llm_client("researcher"),
            config=evolution,
            services=ctx.services,
            exploration_mode=mode,
            topic=ctx.demo_topic,
            coverage=ctx.coverage,
            experiences=ctx.experiences,
            pool_factor_ids=list(ctx.pool_factors),
            prior_critic_feedback=state.get("critic_feedback_history", []),
            chunk_library_map=ctx.chunk_library_map,
            rag_citations=citations,
            mechanism_cards=mechanism_cards,
        )
        return {
            "seed_index": seed_index,
            "seed_id": run.seed_id,
            "exploration_mode": mode,
            "iteration": 0,
            "coder_attempt": 0,
            "sandbox_feedback_history": [],
            "hypothesis": hypothesis,
            "revision_plan": None,
            "factor_family": hypothesis.factor_family,
            "seed_evaluated_delta": state.get("seed_evaluated_delta", 0),
            "candidate_signal_accepted": False,
            "active_node_id": node_id,
            "rag_citations": _citations(citations, hypothesis),
            "seed_evidence_review": (
                review_seed_evidence(hypothesis, mode, mechanism_cards)
                if evolution.use_idea_rag
                else None
            ),
            "critic_review": None,
            "last_event_id": run.emit(
                "hypothesis",
                "researcher",
                node_id,
                NodeStatus.PENDING,
                message=f"factor_family={hypothesis.factor_family.value}",
            ),
        }

    def critic(state: SeedGraphState, config: RunnableConfig) -> SeedGraphState:
        run = bind(state, config)
        ctx = run.ctx
        node_id = state.get("active_node_id")
        assert node_id is not None
        review = state.get("seed_evidence_review") if state.get("iteration", 0) == 0 else None
        if review is None:
            review = run_critic(
                client=ctx.get_llm_client("critic"),
                config=evolution,
                services=ctx.services,
                proposal=_proposal(state),
                parent_code=run.parent_code(),
                chunk_library_map=ctx.chunk_library_map,
            )
        if review.decision == CriticDecision.APPROVE:
            return {
                "critic_review": review,
                "last_event_id": run.emit("critic_review", "critic", node_id, NodeStatus.APPROVED),
            }

        attempt = state.get("critic_attempt", 0)
        can_retry = attempt < evolution.max_critic_retries
        status = NodeStatus.REJECTED if can_retry else NodeStatus.ABANDONED
        node = run.make_node(
            status=status,
            action=None if can_retry else AgentDecision.ABANDON,
            critic_review=review,
        )
        update = run.persist_node(node)
        run.emit("critic_review", "critic", node_id, NodeStatus.REJECTED)
        update["critic_review"] = review
        update["critic_feedback_history"] = [*state.get("critic_feedback_history", []), review]
        update["last_event_id"] = run.emit("decision", "critic", node_id, status)
        if can_retry:
            update["critic_attempt"] = attempt + 1
        else:
            update["terminal_status"] = status
        return update

    def route_critic(
        state: SeedGraphState,
    ) -> Literal["coder", "researcher", "diagnostician", "__end__"]:
        if state.get("terminal_status") is not None:
            return end
        review = state.get("critic_review")
        assert review is not None
        if review.decision == CriticDecision.APPROVE:
            return "coder"
        return "researcher" if state.get("iteration", 0) == 0 else "diagnostician"

    def coder(state: SeedGraphState, config: RunnableConfig) -> SeedGraphState:
        run = bind(state, config)
        seed_index = _seed_index(state)
        iteration = state.get("iteration", 0)
        critic_attempt = state.get("critic_attempt", 0)
        coder_attempt = state.get("coder_attempt", 0)
        node_id = format_node_id(
            seed_index=seed_index,
            iteration=iteration,
            critic_attempt=critic_attempt,
            coder_attempt=coder_attempt,
        )
        previous_failed_code = None
        feedback = state.get("sandbox_feedback_history", [])
        if coder_attempt > 0:
            previous = run.find_node(
                format_node_id(
                    seed_index=seed_index,
                    iteration=iteration,
                    critic_attempt=critic_attempt,
                    coder_attempt=coder_attempt - 1,
                )
            )
            if (
                previous is not None
                and previous.status == NodeStatus.SANDBOX_FAILED
                and previous.code is not None
                and previous.sandbox_report is not None
            ):
                previous_failed_code = previous.code
                # On resume the persisted node can be newer than the in-memory feedback.
                if not feedback or feedback[-1] != previous.sandbox_report:
                    feedback = [*feedback, previous.sandbox_report]
        parent_code = run.parent_code()
        code = run_coder(
            client=run.ctx.get_llm_client("coder"),
            proposal=_proposal(state),
            config=evolution,
            parent_code=parent_code,
            previous_failed_code=previous_failed_code,
            sandbox_feedback=feedback,
        )
        code_diff = None
        if parent_code is not None:
            code_diff = compute_code_diff(
                parent_code,
                code,
                fromfile=f"{state.get('base_node_id')}.py",
                tofile=f"{node_id}.py",
            )
        return {
            "active_node_id": node_id,
            "code": code,
            "code_diff": code_diff,
            "last_event_id": run.emit("coding", "coder", node_id, NodeStatus.APPROVED),
        }

    def sandbox(state: SeedGraphState, config: RunnableConfig) -> SeedGraphState:
        run = bind(state, config)
        ctx = run.ctx
        node_id, code = state.get("active_node_id"), state.get("code")
        assert node_id is not None and code is not None
        signal, report = ctx.services.execute_factor_in_sandbox(
            code, ctx.df, config=evolution, parent_code=run.parent_code()
        )
        if report.passed and signal is not None:
            event_id = run.emit("sandbox", "coder", node_id, NodeStatus.APPROVED)
            sandbox_signals[id(ctx), node_id] = signal
            return {"sandbox_report": report, "last_event_id": event_id}

        status = NodeStatus.SANDBOX_FAILED
        update = run.persist_node(run.make_node(status=status, sandbox_report=report))
        run.emit("sandbox", "coder", node_id, status)
        update["sandbox_report"] = report
        update["sandbox_feedback_history"] = [*state.get("sandbox_feedback_history", []), report]
        update["last_event_id"] = run.emit("decision", "coder", node_id, status)
        attempt = state.get("coder_attempt", 0)
        if attempt < evolution.max_coder_retries:
            update["coder_attempt"] = attempt + 1
        else:
            update["terminal_status"] = status
        return update

    def route_sandbox(state: SeedGraphState) -> Literal["coder", "evaluate", "__end__"]:
        if state.get("terminal_status") is not None:
            return end
        if state["active_node_id"] == state.get("last_persisted_node_id"):
            return "coder"
        return "evaluate"

    def evaluate(state: SeedGraphState, config: RunnableConfig) -> SeedGraphState:
        run = bind(state, config)
        ctx = run.ctx
        node_id, sandbox_report = state.get("active_node_id"), state.get("sandbox_report")
        assert node_id is not None and sandbox_report is not None
        signal = sandbox_signals.pop((id(ctx), node_id))
        report: DiagnosisReport = ctx.evaluator.evaluate(
            signal,
            ctx.diagnostic_frame if ctx.diagnostic_frame is not None else ctx.df,
            ctx.labels,
            factor_id=node_id,
            pool_factors=ctx.pool_factors,
            alpha158_factors=ctx.alpha158_factors,
            sandbox_report=sandbox_report,
        )
        iteration = state.get("iteration", 0)
        fitness = report.fitness.total_score
        if report.gate.passed:
            action, status = AgentDecision.ACCEPT, NodeStatus.ACCEPTED
        else:
            best_fitness = state.get("best_fitness")
            degraded = iteration > 0 and best_fitness is not None and fitness < best_fitness
            exhausted = (
                iteration + 1 >= evolution.max_iter_per_seed
                or ctx.evaluated + 1 >= evolution.budget
            )
            action = AgentDecision.ABANDON if exhausted else AgentDecision.REFINE
            status = NodeStatus.ABANDONED if exhausted else NodeStatus.REFINED
            if degraded:
                status = NodeStatus.REVERTED
        node = run.make_node(
            action=action, status=status, sandbox_report=sandbox_report, diagnosis=report
        )

        update: SeedGraphState = {
            "diagnosis": report,
            "current_node_id": node_id,
            "seed_evaluated_delta": state.get("seed_evaluated_delta", 0) + 1,
            "candidate_signal_accepted": report.gate.passed,
        }
        if status in (NodeStatus.ACCEPTED, NodeStatus.REFINED):
            update["best_node_id"] = node_id
            update["best_fitness"] = fitness
            update["best_code"] = node.code
        accepted_signal = (
            (signal * report.signal_sign).rename(node_id) if report.gate.passed else None
        )
        update.update(run.finalize_evaluation(node, accepted_signal=accepted_signal))
        if action != AgentDecision.REFINE:
            update["terminal_status"] = _decision_status(node)
        return update

    def diagnostician(state: SeedGraphState, config: RunnableConfig) -> SeedGraphState:
        run = bind(state, config)
        ctx = run.ctx
        current_id = state.get("current_node_id")
        resuming = state.get("resume_mid_seed", False)
        history = run.history()
        current = run.find_node(current_id)
        if current is None or current.diagnosis is None:
            current = next((node for node in reversed(history) if node.diagnosis is not None), None)
            if current is None:
                raise ValueError(f"Cannot refine {run.seed_id} without an evaluated node")
        best_id = state.get("best_node_id")
        best = current if best_id == current.node_id else run.find_node(best_id)
        if best is None:
            best = max(
                (node for node in [*history, current] if node.diagnosis is not None),
                key=lambda node: (_fitness(node), node.iteration),
            )
        reverted = current.node_id != best.node_id or current.status == NodeStatus.REVERTED
        next_iteration = current.iteration + 1
        # A resume can also carry attempts already spent on the next iteration.
        retrying = state.get("iteration") == next_iteration
        critic_attempt = state.get("critic_attempt", 0) if retrying else 0
        feedback = state.get("critic_feedback_history", []) if retrying else []
        citations: list[str] = []
        plan = run_diagnostician(
            client=ctx.get_llm_client("diagnostician"),
            config=evolution,
            services=ctx.services,
            current_node=current,
            best_node=best,
            factor_family=state.get("factor_family"),
            seed_history=history,
            experiences=ctx.experiences,
            prior_critic_feedback=feedback,
            reverted=reverted,
            chunk_library_map=ctx.chunk_library_map,
            rag_citations=citations,
        )

        update: SeedGraphState = {
            "resume_mid_seed": False,
            "seed_evaluated_delta": state.get("seed_evaluated_delta", 0),
            "candidate_signal_accepted": False,
        }
        if plan.decision == AgentDecision.ABANDON:
            return {**update, **run.abandon_evaluation(current, lesson=plan.attribution_summary)}
        if current.iteration > 0:
            run.record_experience(current, lesson=plan.attribution_summary)

        coder_attempt = state.get("coder_attempt", 0) if resuming else 0
        node_id = format_node_id(
            seed_index=_seed_index(state),
            iteration=next_iteration,
            critic_attempt=critic_attempt,
            coder_attempt=coder_attempt,
        )
        next_state: SeedGraphState = {
            "seed_id": run.seed_id,
            "iteration": next_iteration,
            "critic_attempt": critic_attempt,
            "coder_attempt": coder_attempt,
            "critic_feedback_history": feedback,
            "sandbox_feedback_history": state.get("sandbox_feedback_history", [])
            if resuming
            else [],
            "parent_id": best.node_id,
            "base_node_id": best.node_id,
            "reverted_from": current.node_id if reverted else None,
            "current_node_id": current.node_id,
            "best_node_id": best.node_id,
            "best_fitness": _fitness(best),
            "best_code": best.code,
            "active_node_id": node_id,
            "revision_plan": plan,
            "critic_review": None,
            "rag_citations": _citations(citations, plan),
            "last_event_id": run.emit(
                "revision_plan",
                "diagnostician",
                node_id,
                NodeStatus.REVERTED if reverted else NodeStatus.REFINED,
            ),
        }
        return {**update, **next_state}

    def route_evaluate(state: SeedGraphState) -> Literal["diagnostician", "__end__"]:
        return end if state.get("terminal_status") is not None else "diagnostician"

    def route_diagnostician(state: SeedGraphState) -> Literal["critic", "__end__"]:
        return end if state.get("terminal_status") is not None else "critic"

    graph = StateGraph(SeedGraphState)
    graph.add_node("researcher", researcher)
    graph.add_node("critic", critic)
    graph.add_node("coder", coder)
    graph.add_node("sandbox", sandbox)
    graph.add_node("evaluate", evaluate)
    graph.add_node("diagnostician", diagnostician)
    graph.add_conditional_edges(START, route_entry)
    graph.add_edge("researcher", "critic")
    graph.add_conditional_edges("critic", route_critic)
    graph.add_edge("coder", "sandbox")
    graph.add_conditional_edges("sandbox", route_sandbox)
    graph.add_conditional_edges("evaluate", route_evaluate)
    graph.add_conditional_edges("diagnostician", route_diagnostician)
    steps_per_iteration = 6 + 2 * (evolution.max_critic_retries + evolution.max_coder_retries)
    return graph.compile().with_config(
        recursion_limit=max(25, 1 + evolution.max_iter_per_seed * steps_per_iteration)
    )


def _infer_resume_node_id(
    nodes: Sequence[EvolutionNode], *, max_iter_per_seed: int, evaluated: int, budget: int
) -> str | None:
    """Return the latest durable evaluation of the last seed if it can still refine."""
    if not nodes or evaluated >= budget:
        return None
    seed_nodes = [node for node in nodes if node.seed_id == nodes[-1].seed_id]
    if any(_closes_seed(node) for node in seed_nodes):
        return None
    latest_evaluated = next(
        (node for node in reversed(seed_nodes) if node.diagnosis is not None), None
    )
    if (
        latest_evaluated is not None
        and latest_evaluated.status in (NodeStatus.REFINED, NodeStatus.REVERTED)
        and latest_evaluated.iteration < max_iter_per_seed - 1
    ):
        return latest_evaluated.node_id
    return None


def _save_run_summaries(ctx: RuntimeContext) -> None:
    assert ctx.usage is not None and ctx.coverage is not None
    save_usage_summary(ctx.usage, ctx.run_dir / "usage.json")
    update_chapter_coverage(ctx.run_dir, ctx.coverage)


def _save_run_manifest(
    ctx: RuntimeContext,
    *,
    status: Literal["running", "paused", "failed", "completed"],
    last_event_id: str,
    resume_from_node_id: str | None = None,
) -> None:
    save_manifest(
        ctx.run_dir,
        RunManifest(
            exp_id=ctx.exp_id,
            ablation_name=ctx.config.evolution.ablation_name,
            is_mock=False,
            status=status,
            budget=ctx.config.evolution.budget,
            evaluated=ctx.evaluated,
            last_event_id=last_event_id,
            resume_from_node_id=resume_from_node_id,
        ),
    )


def _finish_run(
    ctx: RuntimeContext,
    *,
    status: Literal["paused", "failed", "completed"],
    message: str = "",
    resume_from_node_id: str | None = None,
) -> None:
    _save_run_summaries(ctx)
    event = ctx.emit_event(
        stage="finish",
        payload=RunPayload(
            status=status, budget=ctx.config.evolution.budget, evaluated=ctx.evaluated
        ),
        message=message,
    )
    _save_run_manifest(
        ctx, status=status, last_event_id=event.event_id, resume_from_node_id=resume_from_node_id
    )


def _load_resume_metadata(
    config: ExperimentConfig, run_dir: Path, exp_id: str
) -> tuple[RunManifest, ExperimentConfig]:
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Cannot resume without run directory: {run_dir}")
    snapshot_path = run_dir / "config_snapshot.yaml"
    for path in (run_dir / "manifest.json", snapshot_path):
        if not path.is_file():
            raise FileNotFoundError(f"Cannot resume without {path}")

    manifest = load_manifest(run_dir)
    if manifest.exp_id != exp_id:
        raise ValueError(f"Manifest exp_id {manifest.exp_id!r} does not match {exp_id!r}")
    if manifest.is_mock:
        raise ValueError("Cannot resume a mock run with the production evolution driver.")
    snapshot = load_experiment_config(snapshot_path)
    # Only the evaluation budget can change, and only upwards.
    current = config.model_dump(exclude={"evolution": {"budget"}})
    saved = snapshot.model_dump(exclude={"evolution": {"budget"}})
    if current != saved:
        field_path: list[str] = []
        while isinstance(current, dict) and isinstance(saved, dict):
            field = next(key for key in current if current[key] != saved[key])
            field_path.append(field)
            current, saved = current[field], saved[field]
        raise ValueError(
            f"Cannot resume: {'.'.join(field_path)} does not match config_snapshot.yaml"
        )
    if config.evolution.budget < manifest.evaluated:
        raise ValueError(
            f"Cannot resume: budget is below {manifest.evaluated} manifest evaluations"
        )
    if config.evolution.budget < snapshot.evolution.budget:
        raise ValueError("Cannot resume: budget cannot decrease from config_snapshot.yaml")
    return manifest, snapshot


def _restore_run_progress(ctx: RuntimeContext, manifest: RunManifest) -> list[EventRecord]:
    ctx.nodes = load_evolution_tree(ctx.run_dir)
    ctx.evaluated = sum(node.diagnosis is not None for node in ctx.nodes)
    if ctx.config.evolution.budget < ctx.evaluated:
        raise ValueError(f"Cannot resume: budget is below {ctx.evaluated} persisted evaluations")

    ctx.experiences = load_experience_memory(ctx.run_dir)
    saved_libraries = load_chunk_libraries(ctx.run_dir)
    if ctx.services.chunk_libraries is not None:
        ctx.chunk_library_map.update(ctx.services.chunk_libraries())
        if not saved_libraries.items() <= ctx.chunk_library_map.items():
            raise ValueError("Saved source libraries disagree with the pinned index")
        ctx.coverage = aggregate_chapter_coverage(
            ctx.exp_id,
            ctx.nodes,
            chunk_library_map=ctx.chunk_library_map,
            authoritative_libraries=True,
            updated_at=datetime.now(UTC),
        )
    else:
        ctx.chunk_library_map.update(saved_libraries)
        ctx.coverage = load_chapter_coverage(ctx.run_dir) or aggregate_chapter_coverage(
            ctx.exp_id,
            ctx.nodes,
            chunk_library_map=ctx.chunk_library_map,
        )
    usage_path = ctx.run_dir / "usage.json"
    if usage_path.exists():
        ctx.usage = load_usage_summary(usage_path)
    events = load_events(ctx.run_dir)
    ctx.event_seq = max(
        parse_event_seq(manifest.last_event_id or "") or 0,
        max((parse_event_seq(event.event_id) or 0 for event in events), default=0),
    )
    return events


def _replace_config_snapshot(config: ExperimentConfig, snapshot_path: Path) -> None:
    with NamedTemporaryFile(dir=snapshot_path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        save_config_snapshot(config, temporary_path)
        temporary_path.replace(snapshot_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _rebuild_accepted_pool(ctx: RuntimeContext) -> None:
    for node in ctx.nodes:
        if node.status != NodeStatus.ACCEPTED:
            continue
        if node.code is None or node.diagnosis is None:
            raise ValueError(f"Accepted node {node.node_id!r} is missing its code or diagnosis")
        signal, report = ctx.services.execute_factor_in_sandbox(
            node.code, ctx.df, config=ctx.config.evolution, parent_code=None
        )
        if not report.passed or signal is None:
            raise RuntimeError(
                f"Failed to rebuild accepted pool factor {node.node_id!r} during resume: "
                f"{report.error_message}"
            )
        ctx.pool_factors[node.node_id] = (signal * node.diagnosis.signal_sign).rename(node.node_id)


def _reconcile_progress(ctx: RuntimeContext, events: Sequence[EventRecord]) -> None:
    assert ctx.coverage is not None
    coverage_updated_at = ctx.coverage.updated_at
    gates = {event.node_id for event in events if event.event_type == "gate_evaluated"}
    lessons = {entry.node_id for entry in ctx.experiences}
    decisions = {
        event.node_id: event.payload.status
        for event in events
        if event.stage == "decision" and isinstance(event.payload, NodePayload)
    }
    evaluated = 0
    for node in ctx.nodes:
        if node.created_at is not None and (
            coverage_updated_at is None or node.created_at > coverage_updated_at
        ):
            _record_node_coverage(ctx, node)
        if node.diagnosis is not None:
            evaluated += 1
            if _closes_seed(node) and node.node_id not in lessons:
                family = _resume_factor_family(ctx, node.seed_id, {node.node_id}, events)
                run = _SeedRun({"seed_id": node.seed_id, "factor_family": family}, ctx, True, None)
                run.record_experience(node)
            if node.node_id not in gates:
                ctx.emit_event(
                    stage="diagnosing",
                    role="diagnostics",
                    seed_id=node.seed_id,
                    node_id=node.node_id,
                    payload=_gate_payload(node.diagnosis),
                    message="Recovered gate from the evolution tree.",
                )
        status = _decision_status(node)
        saved = decisions.get(node.node_id)
        if saved is None or (status == NodeStatus.ABANDONED and saved != status):
            ctx.emit_event(
                stage="decision",
                role="diagnostics",
                seed_id=node.seed_id,
                node_id=node.node_id,
                payload=NodePayload(status=status, evaluated=evaluated),
                message="Recovered decision from the evolution tree.",
            )


def _resume_factor_family(
    ctx: RuntimeContext, seed_id: str, seed_node_ids: set[str], events: Sequence[EventRecord]
) -> FactorFamily | None:
    families = {f"factor_family={family.value}": family for family in FactorFamily}
    for event in reversed(events):
        if event.seed_id == seed_id and event.stage == "hypothesis" and event.message in families:
            return families[event.message]
    return next(
        (
            entry.factor_family
            for entry in reversed(ctx.experiences)
            if entry.node_id in seed_node_ids
        ),
        None,
    )


def _resume_seed_state(
    ctx: RuntimeContext, manifest: RunManifest, events: Sequence[EventRecord]
) -> SeedGraphState | None:
    evolution = ctx.config.evolution
    cursor = manifest.resume_from_node_id or _infer_resume_node_id(
        ctx.nodes,
        max_iter_per_seed=evolution.max_iter_per_seed,
        evaluated=ctx.evaluated,
        budget=evolution.budget,
    )
    if cursor is None or not ctx.nodes:
        return None
    seed_nodes = [node for node in ctx.nodes if node.seed_id == ctx.nodes[-1].seed_id]
    if any(_closes_seed(node) for node in seed_nodes):
        return None
    checkpoint = next((node for node in seed_nodes if node.node_id == cursor), None)
    if checkpoint is None or checkpoint.status not in (NodeStatus.REFINED, NodeStatus.REVERTED):
        return None

    evaluated_nodes = [node for node in seed_nodes if node.diagnosis is not None]
    if not evaluated_nodes:
        return None
    # A node can reach disk before the manifest advances to it.
    current = evaluated_nodes[-1]
    if current.iteration >= evolution.max_iter_per_seed - 1 or current.status not in (
        NodeStatus.REFINED,
        NodeStatus.REVERTED,
    ):
        return None
    if any(
        event.node_id == current.node_id
        and event.stage == "decision"
        and isinstance(event.payload, NodePayload)
        and event.payload.status == NodeStatus.ABANDONED
        for event in events
    ):
        return None
    best = max(evaluated_nodes, key=lambda node: (_fitness(node), node.iteration))
    seed_index = parse_seed_index(current.seed_id) or 1
    iteration = current.iteration + 1
    attempt_pattern = re.compile(rf"s{seed_index:03d}_i{iteration}_c(\d+)_r\d+")
    critic_feedback: list[CriticReview] = []
    sandbox_feedback: list[SandboxReport] = []
    critic_attempt = 0
    for node in seed_nodes:
        if node.iteration != iteration:
            continue
        match = attempt_pattern.fullmatch(node.node_id)
        persisted_attempt = int(match[1]) if match else 0
        if node.status == NodeStatus.REJECTED and node.critic_review is not None:
            critic_feedback.append(node.critic_review)
            sandbox_feedback.clear()
            critic_attempt = max(critic_attempt, persisted_attempt + 1)
        elif node.status == NodeStatus.SANDBOX_FAILED and node.sandbox_report is not None:
            sandbox_feedback.append(node.sandbox_report)
            critic_attempt = max(critic_attempt, persisted_attempt)
    if len(sandbox_feedback) > evolution.max_coder_retries:
        return None

    seed_node_ids = {node.node_id for node in seed_nodes}
    for event in events:
        if event.seed_id != current.seed_id or event.node_id in seed_node_ids:
            continue
        if match := attempt_pattern.fullmatch(event.node_id or ""):
            critic_attempt = max(critic_attempt, int(match[1]) + 1)
    return {
        "resume_mid_seed": True,
        "seed_index": seed_index,
        "seed_id": current.seed_id,
        "iteration": iteration,
        "critic_attempt": max(len(critic_feedback), critic_attempt),
        "critic_feedback_history": critic_feedback,
        "coder_attempt": len(sandbox_feedback),
        "sandbox_feedback_history": sandbox_feedback,
        "current_node_id": current.node_id,
        "best_node_id": best.node_id,
        "best_fitness": _fitness(best),
        "best_code": best.code,
        "factor_family": _resume_factor_family(ctx, current.seed_id, seed_node_ids, events),
        "seed_nodes": seed_nodes,
        "seed_evaluated_delta": 0,
        "candidate_signal_accepted": False,
    }


def _trailing_empty_seeds(nodes: Sequence[EvolutionNode], *, max_coder_retries: int) -> int:
    count = 0
    for _, group in groupby(reversed(nodes), key=lambda node: node.seed_id):
        seed_nodes = list(group)
        if any(node.diagnosis is not None for node in seed_nodes):
            break
        last = seed_nodes[0]
        coder_attempt = re.search(r"_r(\d+)$", last.node_id)
        exhausted_sandbox = (
            last.status == NodeStatus.SANDBOX_FAILED
            and coder_attempt is not None
            and int(coder_attempt[1]) >= max_coder_retries
        )
        if _closes_seed(last) or exhausted_sandbox:
            count += 1
    return count


@contextmanager
def _run_writer_lock(run_dir: Path, exp_id: str) -> Iterator[None]:
    digest = hashlib.sha256(str(run_dir.resolve()).encode("utf-8")).hexdigest()[:16]
    lock_path = Path(gettempdir()) / f"bookalpha-run-{digest}.lock"
    # Keep the same inode available for future lock attempts. Closing releases the lock.
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                f"Run {exp_id!r} is already locked by another active evolution process."
            ) from None
        yield


def _run_evolution_loop(
    config: ExperimentConfig,
    *,
    exp_id: str,
    resume: bool = False,
    services: EvolutionServices | None = None,
    on_event: EventCallback | None = None,
    single_seed: bool = False,
    topic: str | None = None,
) -> Path:
    if (
        not exp_id.strip()
        or exp_id in {".", ".."}
        or any(character in exp_id for character in "/\\\0")
        or Path(exp_id).name != exp_id
    ):
        raise ValueError("exp_id must be a single directory name")
    if config.evolution.budget <= 0:
        raise ValueError("Evolution budget must be positive")
    run_dir = Path(config.base.paths.runs_dir) / exp_id
    with _run_writer_lock(run_dir, exp_id):
        return _run_locked_evolution_loop(
            config,
            run_dir=run_dir,
            exp_id=exp_id,
            resume=resume,
            services=services,
            on_event=on_event,
            single_seed=single_seed,
            topic=topic,
        )


def _resolve_run_services(
    config: ExperimentConfig,
    run_dir: Path,
    services: EvolutionServices | None,
    *,
    resume: bool,
) -> tuple[EvolutionServices, str | None]:
    if services is not None:
        return services, None
    if not (config.evolution.use_idea_rag or config.evolution.use_remediation_rag):
        return default_evolution_services(config), None

    from bookalpha.rag.index import IndexLayout, load_run_index_version

    if resume:
        version = load_run_index_version(run_dir)
        if version is None:
            raise ValueError(
                "Cannot resume: this run did not record its RAG index version. "
                "Start a new experiment to use a versioned index."
            )
    else:
        version = IndexLayout(config.rag).published_version()
        if version is None:
            raise FileNotFoundError("No versioned RAG indexes. Run scripts/ingest_books.py first.")
    return default_evolution_services(config, index_version=version), version


def _run_locked_evolution_loop(
    config: ExperimentConfig,
    *,
    run_dir: Path,
    exp_id: str,
    resume: bool,
    services: EvolutionServices | None,
    on_event: EventCallback | None,
    single_seed: bool,
    topic: str | None,
) -> Path:
    evolution = config.evolution
    budget = evolution.budget
    manifest, snapshot = None, None
    if resume:
        manifest, snapshot = _load_resume_metadata(config, run_dir, exp_id)
        if manifest.status == "completed" and manifest.evaluated >= budget:
            return run_dir
        snapshot_prompts(run_dir, resume=True)
    elif run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")

    resolved_services, index_version = _resolve_run_services(
        config, run_dir, services, resume=resume
    )
    release_path: Path | None = None
    release_digest: str | None = None
    if index_version is not None:
        from bookalpha.rag.index import RUN_INDEX_RELEASE_FILE, IndexLayout

        release_path = run_dir / RUN_INDEX_RELEASE_FILE
        release_digest = IndexLayout(config.rag).release_digest(index_version)
        if resume:
            saved = (
                release_path.read_text(encoding="ascii").strip()
                if release_path.exists()
                else (None)
            )
            if saved != release_digest:
                raise ValueError("Cannot resume: the pinned RAG release manifest changed")
    ctx = _load_runtime_context(
        config, resolved_services, exp_id=exp_id, run_dir=run_dir, on_event=on_event
    )
    ctx.demo_topic = topic
    initial_state: SeedGraphState | None = None
    consecutive_non_evaluated = 0
    if manifest is None:
        run_dir.mkdir(parents=True, exist_ok=False)
        snapshot_prompts(run_dir, resume=False)
        if index_version is not None:
            from bookalpha.rag.index import save_run_index_version

            save_run_index_version(run_dir, index_version)
        if release_path is not None and release_digest is not None:
            release_path.write_text(release_digest + "\n", encoding="ascii")
    else:
        events = _restore_run_progress(ctx, manifest)
        _rebuild_accepted_pool(ctx)
        _reconcile_progress(ctx, events)
        if ctx.evaluated < budget:
            initial_state = _resume_seed_state(ctx, manifest, events)
        if manifest.status == "paused":
            consecutive_non_evaluated = _trailing_empty_seeds(
                ctx.nodes, max_coder_retries=evolution.max_coder_retries
            )
    snapshot_path = run_dir / "config_snapshot.yaml"
    if snapshot is None:
        save_config_snapshot(config, snapshot_path)
    elif budget > snapshot.evolution.budget:
        _replace_config_snapshot(config, snapshot_path)
    if ctx.evaluated >= budget:
        _finish_run(ctx, status="completed")
        return run_dir

    seed_index = max((parse_seed_index(node.seed_id) or 0 for node in ctx.nodes), default=0) + 1
    start = ctx.emit_event(
        stage="start",
        payload=RunPayload(status="running", budget=budget, evaluated=ctx.evaluated),
        message="Resuming evolution run." if resume else "",
    )
    _save_run_summaries(ctx)
    _save_run_manifest(
        ctx,
        status="running",
        last_event_id=start.event_id,
        resume_from_node_id=initial_state.get("current_node_id") if initial_state else None,
    )

    last_event_id = start.event_id
    try:
        graph = build_evolution_graph(
            config, services=resolved_services, on_event=on_event, context=ctx
        )
        while ctx.evaluated < budget and consecutive_non_evaluated < 5:
            if initial_state is None:
                initial_state = {
                    "seed_index": seed_index,
                    "seed_id": format_seed_id(seed_index),
                    "exploration_mode": schedule_exploration_mode_for_seed(
                        seed_index,
                        evolution.exploration_quotas,
                        random_seed=config.base.random_seed,
                        use_idea_rag=evolution.use_idea_rag,
                    ),
                    "resume_mid_seed": False,
                    "iteration": 0,
                    "critic_attempt": 0,
                    "coder_attempt": 0,
                    "parent_id": None,
                    "base_node_id": None,
                    "reverted_from": None,
                    "critic_feedback_history": [],
                    "sandbox_feedback_history": [],
                    "seed_nodes": [],
                    "seed_evaluated_delta": 0,
                    "candidate_signal_accepted": False,
                }
            result: SeedGraphState = graph.invoke(
                initial_state,
                config={"configurable": {"runtime_context": ctx, "persist_artifacts": True}},
            )
            if result.get("seed_evaluated_delta", 0) > 0 or initial_state.get("resume_mid_seed"):
                consecutive_non_evaluated = 0
            else:
                consecutive_non_evaluated += 1

            last_event_id = result.get("last_event_id") or last_event_id
            _save_run_summaries(ctx)
            _save_run_manifest(ctx, status="running", last_event_id=last_event_id)
            if single_seed:
                break
            seed_index = _seed_index(initial_state) + 1
            initial_state = None
    except (KeyboardInterrupt, Exception) as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        seed_nodes = (
            [node for node in ctx.nodes if node.seed_id == initial_state.get("seed_id")]
            if initial_state is not None
            else []
        )
        _finish_run(
            ctx,
            status="paused" if interrupted else "failed",
            message=str(error) or type(error).__name__,
            resume_from_node_id=_infer_resume_node_id(
                seed_nodes,
                max_iter_per_seed=evolution.max_iter_per_seed,
                evaluated=ctx.evaluated,
                budget=budget,
            ),
        )
        raise

    if ctx.evaluated < budget and not single_seed:
        message = (
            "Circuit breaker tripped: 5 consecutive seeds finished without any valid evaluation."
        )
        _finish_run(ctx, status="failed", message=message)
        raise RuntimeError(message)
    _finish_run(ctx, status="completed")
    return run_dir


def run_evolution_loop(config: ExperimentConfig, *, exp_id: str, resume: bool = False) -> Path:
    """Run an evolution experiment and return its artifact directory."""
    return _run_evolution_loop(config, exp_id=exp_id, resume=resume)


def run_single_seed_demo(
    config: ExperimentConfig, *, exp_id: str, topic: str | None = None
) -> Path:
    """Finish exactly one seed, including rejected seeds, without starting a batch."""
    demo = config.model_copy(deep=True)
    demo.evolution.ablation_name = "live_demo"
    return _run_evolution_loop(demo, exp_id=exp_id, single_seed=True, topic=topic)
