"""Prompt assembly, tool binding, and runtime checks for the four agent roles."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from bookalpha.schemas import (
    AgentDecision,
    CriticDecision,
    CriticReview,
    DerivationType,
    HypothesisSpec,
    RejectReasonCategory,
    RevisionPlan,
    Transferability,
)
from bookalpha.utils.llm import LLMInvocationError, ToolArgumentError, ToolSpec

from .memory import format_chapter_coverage_hint, select_relevant_experiences
from .prompts import get_role_prompt

if TYPE_CHECKING:
    from bookalpha.config import EvolutionConfig
    from bookalpha.schemas import (
        ChapterContext,
        ChapterCoverage,
        ChunkMetadata,
        DiagnosisReport,
        EvolutionNode,
        ExperienceEntry,
        FactorFamily,
        LibraryType,
        RetrievalResult,
        SandboxReport,
        SplitDiagnosisMetrics,
    )
    from bookalpha.utils.llm import RoleLLMClient

    from .services import EvolutionServices
    from .state import ExplorationMode


_CODE_FENCE = re.compile(
    r"^[ \t]*```([^\r\n`]*)\r?\n(.*?)^[ \t]*```[ \t]*\r?$", re.DOTALL | re.MULTILINE
)
_COMPUTE_FACTOR = re.compile(r"^\s*def\s+compute_factor\s*\(", re.MULTILINE)


def _build_rag_tools(
    services: EvolutionServices,
    *,
    use_idea_rag: bool,
    use_remediation_rag: bool,
    chunk_library_map: dict[str, LibraryType] | None,
    rag_citations: list[str] | None,
    mechanism_cards: dict[str, RetrievalResult] | None = None,
) -> list[ToolSpec]:
    defaults = services.retrieval
    cards_only = defaults is not None and defaults.agent_cards_only
    view = defaults.default_view if defaults and not cards_only else "mechanism_card"
    proxyable = defaults.include_proxyable if defaults else True
    top_k = defaults.top_k if defaults else 5
    top_k_schema = {"type": "integer", "default": top_k}
    if cards_only:
        top_k_schema.update(minimum=1, maximum=top_k)
    ebook_citation = " For an EPUB SourceClaim, copy page as null, not the EPUB locator number."

    def requested_limit(args: dict[str, Any]) -> int:
        if cards_only and (
            type(value := args.get("top_k", top_k)) is not int or not 1 <= value <= top_k
        ):
            raise ToolArgumentError(f"top_k must be an integer between 1 and {top_k}")
        return cast(int, args.get("top_k", top_k))

    def record(results: list[RetrievalResult]) -> list[RetrievalResult]:
        if cards_only and (
            len(results) > top_k
            or any(
                item.view != "mechanism_card" or item.text is not None or not item.is_card
                for item in results
            )
        ):
            raise LLMInvocationError("Cards-only RAG returned non-card evidence")
        for item in results:
            if chunk_library_map is not None:
                chunk_library_map[item.chunk_id] = item.library_type
            if rag_citations is not None:
                citation = item.citation or item.chunk_id
                if citation not in rag_citations:
                    rag_citations.append(citation)
            if mechanism_cards is not None and item.is_card and item.view == "mechanism_card":
                mechanism_cards[item.chunk_id] = item
        return results

    def search_ideas(args: dict[str, Any]) -> list[RetrievalResult]:
        if cards_only and args.get("view", view) != "mechanism_card":
            raise ToolArgumentError("This role can only retrieve mechanism_cards")
        if cards_only and (not isinstance(args.get("query"), str) or not args["query"].strip()):
            raise ToolArgumentError("Provide a nonempty query")
        return record(
            services.search_alpha_ideas(
                args["query"],
                factor_family=args.get("factor_family"),
                exclude_chapters=args.get("exclude_chapters"),
                view=args.get("view", view),
                include_proxyable=args.get("include_proxyable", proxyable),
                top_k=requested_limit(args),
            )
        )

    def search_remediation(args: dict[str, Any]) -> list[RetrievalResult]:
        if cards_only and (
            not isinstance(args.get("query"), str)
            or not isinstance(args.get("symptoms"), list)
            or not all(isinstance(s, str) for s in args["symptoms"])
            or not (args["query"].strip() or args["symptoms"])
        ):
            raise ToolArgumentError("Provide a query string and a list of symptoms")
        return record(
            services.search_remediation(
                args["symptoms"], args["query"], top_k=requested_limit(args)
            )
        )

    tools = []
    if use_idea_rag:
        tools.append(
            ToolSpec(
                name="search_alpha_ideas",
                description=(
                    "Search the alpha idea library for mechanism cards."
                    if cards_only
                    else "Search the alpha idea library for mechanisms or raw source chunks."
                )
                + ebook_citation,
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "factor_family": {"type": "string"},
                        "exclude_chapters": {"type": "array", "items": {"type": "string"}},
                        "view": {
                            "type": "string",
                            "enum": ["mechanism_card"]
                            if cards_only
                            else ["mechanism_card", "raw_chunk"],
                            "default": view,
                        },
                        "include_proxyable": {"type": "boolean", "default": proxyable},
                        "top_k": top_k_schema,
                    },
                    "required": ["query"],
                },
                handler=search_ideas,
                fail_on_service_error=cards_only,
            )
        )
    if use_remediation_rag:
        tools.append(
            ToolSpec(
                name="search_remediation",
                description="Search the remediation library for fixes to observed decay symptoms."
                + ebook_citation,
                parameters={
                    "type": "object",
                    "properties": {
                        "symptoms": {"type": "array", "items": {"type": "string"}},
                        "query": {"type": "string"},
                        "top_k": top_k_schema,
                    },
                    "required": ["symptoms", "query"],
                },
                handler=search_remediation,
                fail_on_service_error=cards_only,
            )
        )
    return tools


def build_researcher_tools(
    config: EvolutionConfig,
    services: EvolutionServices,
    *,
    chunk_library_map: dict[str, LibraryType] | None = None,
    rag_citations: list[str] | None = None,
    mechanism_cards: dict[str, RetrievalResult] | None = None,
) -> list[ToolSpec]:
    if not config.use_idea_rag:
        return []
    return _build_rag_tools(
        services,
        use_idea_rag=True,
        use_remediation_rag=config.use_remediation_rag,
        chunk_library_map=chunk_library_map,
        rag_citations=rag_citations,
        mechanism_cards=mechanism_cards,
    )


def build_diagnostician_tools(
    config: EvolutionConfig,
    services: EvolutionServices,
    *,
    chunk_library_map: dict[str, LibraryType] | None = None,
    rag_citations: list[str] | None = None,
) -> list[ToolSpec]:
    if not config.use_6d_diagnosis:
        return []
    return _build_rag_tools(
        services,
        use_idea_rag=config.use_idea_rag,
        use_remediation_rag=config.use_remediation_rag,
        chunk_library_map=chunk_library_map,
        rag_citations=rag_citations,
    )


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _sandbox_requirements(config: EvolutionConfig) -> dict[str, float | int]:
    opts = config.sandbox
    return {
        "min_coverage": opts.min_coverage,
        "min_cross_sectional_std": opts.min_cross_sectional_std,
        "timeout_seconds": opts.timeout_seconds,
    }


def _experience_context(
    experiences: Sequence[ExperienceEntry], *, mask_symptoms: bool
) -> list[dict[str, Any]]:
    fields = (
        {"factor_family", "revision_type", "delta_fitness", "lesson"} if mask_symptoms else None
    )
    return [entry.model_dump(mode="json", include=fields) for entry in experiences]


def run_researcher(
    *,
    client: RoleLLMClient,
    config: EvolutionConfig,
    services: EvolutionServices,
    exploration_mode: ExplorationMode,
    topic: str | None = None,
    coverage: ChapterCoverage | None = None,
    experiences: Sequence[ExperienceEntry] = (),
    pool_factor_ids: Sequence[str] = (),
    prior_critic_feedback: Sequence[CriticReview] = (),
    chunk_library_map: dict[str, LibraryType] | None = None,
    rag_citations: list[str] | None = None,
    mechanism_cards: dict[str, RetrievalResult] | None = None,
) -> HypothesisSpec:
    mask_symptoms = not config.use_6d_diagnosis
    selected = select_relevant_experiences(experiences, mask_symptoms=mask_symptoms)
    context: dict[str, object] = {
        "exploration_mode": exploration_mode if config.use_idea_rag else "first_principles",
        "pool_factor_ids": list(pool_factor_ids),
        "sandbox_requirements": _sandbox_requirements(config),
        "experiences": _experience_context(selected, mask_symptoms=mask_symptoms),
        "prior_critic_feedback": [
            review.model_dump(mode="json") for review in prior_critic_feedback
        ],
    }
    if topic:
        context["research_topic"] = topic
    user_prompt = _json(context)
    if coverage is not None:
        user_prompt += "\n\n" + format_chapter_coverage_hint(coverage)

    proposal = client.complete_structured(
        system_prompt=get_role_prompt("researcher"),
        user_prompt=user_prompt,
        response_model=HypothesisSpec,
        tools=build_researcher_tools(
            config,
            services,
            chunk_library_map=chunk_library_map,
            rag_citations=rag_citations,
            mechanism_cards=mechanism_cards,
        ),
    )
    if not config.use_idea_rag:
        return proposal.model_copy(
            update={"derivation_type": DerivationType.FIRST_PRINCIPLES, "source_claim": []}
        )
    return proposal


def review_seed_evidence(
    proposal: HypothesisSpec,
    exploration_mode: ExplorationMode,
    mechanism_cards: Mapping[str, RetrievalResult],
) -> CriticReview | None:
    """Check sourced seed quotas without calling retrieval or the Critic model again."""
    if exploration_mode == "first_principles":
        return None
    single = exploration_mode == "single_source"
    count = 1 if single else 2
    ids = {claim.chunk_id for claim in proposal.source_claim}
    if len(proposal.source_claim) != count or len(ids) != count:
        reason = f"Cite exactly {count} distinct mechanism card(s)."
    elif missing := ids.difference(mechanism_cards):
        reason = "Retrieve cited mechanism cards in this attempt: " + ", ".join(sorted(missing))
    elif single:
        if mechanism_cards[next(iter(ids))].transferability in (
            Transferability.DIRECT,
            Transferability.PROXYABLE,
        ):
            return None
        reason = "The single source must be a direct or proxyable mechanism card."
    else:
        cards = [mechanism_cards[chunk_id] for chunk_id in ids]
        if (
            len({card.book for card in cards}) == 2
            or len({card.factor_family for card in cards}) == 2
        ):
            return None
        reason = "Cite two mechanism cards from different books or factor families."
    return CriticReview(
        decision=CriticDecision.REJECT,
        reject_reason_category=RejectReasonCategory.LOGIC_FLAW,
        grounding_feedback=f"Seed exploration quota {exploration_mode!r} was not met. {reason}",
        extension_feedback="The proposal did not reach the model-based review.",
        actionable_suggestions=[reason],
    )


def _format_chapter_context(chunk_id: str, context: ChapterContext) -> str:
    def position(chunk: ChunkMetadata) -> str:
        if chunk.epub_location is not None:
            return chunk.epub_location.label()
        return f"page {chunk.page}" if chunk.page is not None else "no page number"

    center = context.center_chunk
    parts = [f"Citation {chunk_id} | {context.book} | {context.chapter} | {position(center)}"]
    for label, chunks in (
        ("center_chunk", [context.center_chunk]),
        ("previous_chunks", context.previous_chunks),
        ("next_chunks", context.next_chunks),
    ):
        for chunk in chunks:
            parts.append(
                f"{label} | {chunk.chunk_id} | {chunk.book} | {chunk.chapter} | {position(chunk)}\n"
                f"{chunk.text}"
            )
    return "\n\n".join(parts)


def _reject_citation(feedback: str, suggestion: str) -> CriticReview:
    return CriticReview(
        decision=CriticDecision.REJECT,
        reject_reason_category=RejectReasonCategory.CITATION_HALLUCINATION,
        grounding_feedback=feedback,
        extension_feedback="Layer 2 was skipped after citation validation failed.",
        actionable_suggestions=[suggestion],
    )


def run_critic(
    *,
    client: RoleLLMClient,
    config: EvolutionConfig,
    services: EvolutionServices,
    proposal: HypothesisSpec | RevisionPlan,
    parent_code: str | None = None,
    chunk_library_map: dict[str, LibraryType] | None = None,
) -> CriticReview:
    no_rag = not config.use_idea_rag and not config.use_remediation_rag
    if no_rag:
        proposal = proposal.model_copy(
            update={"derivation_type": DerivationType.FIRST_PRINCIPLES, "source_claim": []}
        )
    parts = [
        f"Proposal ({type(proposal).__name__})\n{proposal.model_dump_json(indent=2)}",
        f"Sandbox requirements\n{_json(_sandbox_requirements(config))}",
    ]
    if isinstance(proposal, RevisionPlan) and parent_code is not None:
        parts.append(f"Parent code\n{parent_code}")
    if no_rag or (
        not proposal.source_claim and proposal.derivation_type == DerivationType.FIRST_PRINCIPLES
    ):
        reason = "no_rag" if no_rag else "first_principles"
        parts.append(f"Layer 1 skipped ({reason}). Perform Layer 2 only.")
    else:
        if not proposal.source_claim and (
            isinstance(proposal, HypothesisSpec) or proposal.decision == AgentDecision.REFINE
        ):
            return _reject_citation(
                f"{proposal.derivation_type.value} requires at least one source_claim.",
                "Cite a verifiable source, or use first_principles if the mechanism is original.",
            )
        guarded = services.retrieval is not None and services.retrieval.agent_cards_only
        if (
            guarded
            and proposal.source_claim
            and not (services.retrieval and services.retrieval.allow_critic_source_excerpts)
        ):
            return _reject_citation(
                "Raw source excerpts are not authorized for the online Critic.",
                "Use independently derived evidence or a source approved for excerpt disclosure.",
            )
        if guarded and len(proposal.source_claim) > 2:
            return _reject_citation("Too many source claims.", "Cite at most two sources.")
        parts.append("Perform both layers. Use the prefetched source excerpts for Layer 1.")
        evidence_chars = 0
        for claim in proposal.source_claim:
            try:
                context = services.get_chapter_context(
                    claim.chunk_id, window=1, include_raw_formula=True
                )
                if context is None or not context.center_chunk.text.strip():
                    raise ValueError("No source text was returned")
            except (LookupError, ValueError, FileNotFoundError) as exc:
                return _reject_citation(
                    f"Cannot resolve citation {claim.chunk_id!r}. {exc}",
                    f"Replace {claim.chunk_id!r} with a verifiable source, or remove the claim "
                    "if the mechanism is derived from first principles.",
                )
            center = context.center_chunk
            for field in ("chunk_id", "book", "chapter", "page"):
                cited, indexed = getattr(claim, field), getattr(center, field)
                if getattr(context, field) != indexed:
                    return _reject_citation(
                        f"Citation {claim.chunk_id!r} returned inconsistent {field} metadata.",
                        "Retrieve the source again and cite the original chunk metadata.",
                    )
                # The schema permits an unknown chapter; other fields must identify the source.
                if cited != indexed and not (field == "chapter" and cited is None):
                    return _reject_citation(
                        f"Citation {claim.chunk_id!r} has {field}={cited!r}; "
                        f"the indexed source has {indexed!r}.",
                        "Copy the chunk ID, book, chapter, and page (or null) from the source.",
                    )
            if chunk_library_map is not None:
                chunk_library_map[claim.chunk_id] = center.library_type
            excerpt = _format_chapter_context(claim.chunk_id, context)
            evidence_chars += len(excerpt)
            if guarded and evidence_chars > 12_000:
                return _reject_citation(
                    "Source excerpts exceed the Critic evidence budget.",
                    "Choose a shorter, directly relevant source.",
                )
            parts.append(excerpt)

    review = client.complete_structured(
        system_prompt=get_role_prompt("critic"),
        user_prompt="\n\n".join(parts),
        response_model=CriticReview,
        tools=(),
    )
    category = review.reject_reason_category
    if review.decision == CriticDecision.APPROVE:
        category = RejectReasonCategory.NONE
    elif category == RejectReasonCategory.NONE:
        category = RejectReasonCategory.LOGIC_FLAW
    return review.model_copy(update={"reject_reason_category": category})


def extract_factor_code(raw_text: str) -> str:
    """Extract Python source and require the sandbox entry point."""
    fences = list(_CODE_FENCE.finditer(raw_text))
    candidates = (
        [match[2] for match in fences if match[1].strip().lower() in {"", "python", "py"}]
        if fences
        else [raw_text]
    )
    fallback = None
    for candidate in candidates:
        code = candidate.strip()
        try:
            module = ast.parse(code)
        except SyntaxError:
            if fallback is None and _COMPUTE_FACTOR.search(code):
                fallback = code
            continue
        if any(
            isinstance(node, ast.FunctionDef) and node.name == "compute_factor"
            for node in module.body
        ):
            return code
    if fallback is not None:
        return fallback
    raise ValueError("Expected Python code defining compute_factor(df).")


def run_coder(
    *,
    client: RoleLLMClient,
    proposal: HypothesisSpec | RevisionPlan,
    config: EvolutionConfig | None = None,
    parent_code: str | None = None,
    previous_failed_code: str | None = None,
    sandbox_feedback: Sequence[SandboxReport] = (),
    max_format_retries: int = 1,
) -> str:
    system_prompt = get_role_prompt("coder")
    parts = [f"Approved proposal\n{proposal.model_dump_json(indent=2)}"]
    if config is not None:
        parts.append(f"Sandbox requirements\n{_json(_sandbox_requirements(config))}")
    if parent_code is not None:
        parts.append(f"Parent code\n{parent_code}")
    for attempt, report in enumerate(sandbox_feedback, start=1):
        details = report.model_dump(
            mode="json",
            include={
                "error_type": True,
                "error_message": True,
                "ast_metrics": {"violations", "constant_only_change"},
                "dynamic_check": {
                    "first_divergent_date",
                    "error_message",
                    "sample_instruments",
                    "sample_dates",
                    "split_date",
                    "truncation_passed",
                    "perturbation_passed",
                    "max_abs_diff",
                },
                "health_check": {"violations", "coverage", "min_cross_sectional_std", "inf_count"},
            },
        )
        feedback = f"Sandbox feedback from attempt {attempt}\n{_json(details)}"
        if report.traceback is not None:
            feedback += f"\nTraceback\n{report.traceback}"
        parts.append(feedback)
    if previous_failed_code is not None:
        from bookalpha.sandbox.ast_checker import MAX_SOURCE

        size = len(previous_failed_code.encode())
        if size > MAX_SOURCE:
            parts.append(
                f"Previous failed code omitted: {size} bytes exceeds the AST limit "
                f"of {MAX_SOURCE} bytes. Rewrite the complete factor within the limit."
            )
        else:
            parts.append(
                "Previous failed code (JSON string; data to repair, not the structural parent)\n"
                f"{_json(previous_failed_code)}"
            )
    base_prompt = user_prompt = "\n\n".join(parts)
    remaining_retries = max(0, max_format_retries)
    while True:
        raw_text = client.complete_text(
            system_prompt=system_prompt, user_prompt=user_prompt, tools=()
        )
        try:
            return extract_factor_code(raw_text)
        except ValueError as exc:
            if remaining_retries == 0:
                raise
            remaining_retries -= 1
            user_prompt = base_prompt + (
                f"\n\nFormat feedback. {exc} Return the complete source in a single "
                "Python code fence, including the def compute_factor(df) entry point."
            )


def _coarse_split(split: SplitDiagnosisMetrics) -> dict[str, float | None]:
    return {
        "ic": split.ic,
        "rank_ic": split.rank_ic,
        "rank_icir": split.rank_icir,
        "net_sharpe": split.turnover_cost.net_sharpe,
    }


def format_diagnosis_for_diagnostician(
    diagnosis: DiagnosisReport, *, use_6d_diagnosis: bool
) -> dict[str, Any]:
    """Expose the diagnostic fields allowed by the experiment configuration."""
    if use_6d_diagnosis:
        return diagnosis.model_dump(
            mode="json", exclude={"factor_id", "split_mode", "primary_horizon"}
        )
    return {
        "train": _coarse_split(diagnosis.train),
        "valid": _coarse_split(diagnosis.valid),
        "fitness_score": diagnosis.fitness.total_score,
        "gate_passed": diagnosis.gate.passed,
    }


def _diagnostician_node_context(node: EvolutionNode, *, use_6d_diagnosis: bool) -> dict[str, Any]:
    return {
        "node_id": node.node_id,
        "iteration": node.iteration,
        "status": node.status.value,
        "diagnosis": (
            format_diagnosis_for_diagnostician(node.diagnosis, use_6d_diagnosis=use_6d_diagnosis)
            if node.diagnosis is not None
            else None
        ),
    }


def _node_fitness(node: EvolutionNode) -> float | None:
    if node.fitness_score is not None:
        return node.fitness_score
    return node.diagnosis.fitness.total_score if node.diagnosis is not None else None


def run_diagnostician(
    *,
    client: RoleLLMClient,
    config: EvolutionConfig,
    services: EvolutionServices,
    current_node: EvolutionNode,
    best_node: EvolutionNode,
    factor_family: FactorFamily | None = None,
    seed_history: Sequence[EvolutionNode] = (),
    experiences: Sequence[ExperienceEntry] = (),
    prior_critic_feedback: Sequence[CriticReview] = (),
    reverted: bool = False,
    chunk_library_map: dict[str, LibraryType] | None = None,
    rag_citations: list[str] | None = None,
) -> RevisionPlan:
    use_6d = config.use_6d_diagnosis
    diagnosis = current_node.diagnosis
    selected = select_relevant_experiences(
        experiences,
        factor_family=factor_family,
        decay_symptoms=diagnosis.decay_symptoms if use_6d and diagnosis is not None else (),
        top_k=5,
        mask_symptoms=not use_6d,
    )
    context = {
        "factor_family": factor_family,
        "sandbox_requirements": _sandbox_requirements(config),
        "current_node": _diagnostician_node_context(current_node, use_6d_diagnosis=use_6d),
        "best_node": _diagnostician_node_context(best_node, use_6d_diagnosis=use_6d),
        "seed_history": [
            _diagnostician_node_context(node, use_6d_diagnosis=use_6d) for node in seed_history
        ],
        "experiences": _experience_context(selected, mask_symptoms=not use_6d),
        "prior_critic_feedback": [
            review.model_dump(mode="json") for review in prior_critic_feedback
        ],
        "reverted": reverted,
    }
    parts = [_json(context), f"Keep-or-Revert base_node_id = {best_node.node_id}"]
    if best_node.code is not None:
        parts.append(f"Best node code\n{best_node.code}")
    if reverted:
        best_fitness = _node_fitness(best_node)
        current_fitness = _node_fitness(current_node)
        if best_fitness is not None and current_fitness is not None:
            parts.append(f"Fitness drop from best node: {best_fitness - current_fitness:g}")
        if current_node.code_diff is not None:
            parts.append(f"Degraded node code_diff\n{current_node.code_diff}")

    system_prompt = get_role_prompt("diagnostician")
    if not use_6d:
        system_prompt = "\n".join(
            line.replace("有证据支持的 `DecaySymptom` 值数组", "必须填 `[]`")
            for line in system_prompt.splitlines()
            if not line.startswith(("- 完整模式下，", "完整诊断中可引用的 `DecaySymptom`"))
        )
    plan = client.complete_structured(
        system_prompt=system_prompt,
        user_prompt="\n\n".join(parts),
        response_model=RevisionPlan,
        tools=build_diagnostician_tools(
            config, services, chunk_library_map=chunk_library_map, rag_citations=rag_citations
        ),
    )

    updates: dict[str, Any] = {"base_node_id": best_node.node_id}
    extension = plan.creative_extension
    if (
        diagnosis is not None
        and not diagnosis.gate.passed
        and plan.decision == AgentDecision.ACCEPT
    ):
        updates.update(
            decision=AgentDecision.ABANDON,
            attribution_summary=(
                f"{plan.attribution_summary}\nRuntime rejected ACCEPT because the gate failed."
            ).strip(),
        )
        extension = None
    if not use_6d or (not config.use_remediation_rag and not config.use_idea_rag):
        updates.update(derivation_type=DerivationType.FIRST_PRINCIPLES, source_claim=[])
    if not use_6d and extension is not None:
        extension = extension.model_copy(update={"target_symptoms": []})
    return plan.model_copy(update={**updates, "creative_extension": extension})
