"""Offline tests for the agent prompts, tool bindings, and runtime enforcement."""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock, call, create_autospec

import pytest

from bookalpha.agents.roles import (
    build_diagnostician_tools,
    build_researcher_tools,
    extract_factor_code,
    format_diagnosis_for_diagnostician,
    run_coder,
    run_critic,
    run_diagnostician,
    run_researcher,
)
from bookalpha.agents.services import EvolutionServices
from bookalpha.config import EvolutionConfig, load_experiment_config
from bookalpha.schemas import (
    AgentDecision,
    ChapterContext,
    ChapterCoverage,
    ChapterCoverageEntry,
    ChunkMetadata,
    CreativeExtension,
    CriticDecision,
    CriticReview,
    DecaySymptom,
    DerivationType,
    EvolutionNode,
    ExperienceEntry,
    FactorFamily,
    HypothesisSpec,
    LibraryType,
    NodeStatus,
    RejectReasonCategory,
    RetrievalResult,
    RevisionExtension,
    RevisionPlan,
    SandboxReport,
    SourceClaim,
    Transferability,
)
from bookalpha.schemas.rag import EpubLocation
from bookalpha.utils.llm import RoleLLMClient, ToolSpec

ROOT = Path(__file__).resolve().parents[2]
FACTOR_CODE = 'def compute_factor(df):\n    return df["vwap"] - df["close"]'


def _config(ablation: str = "full") -> EvolutionConfig:
    return load_experiment_config(ROOT / "configs" / "ablations" / f"{ablation}.yaml").evolution


@pytest.fixture
def client() -> Mock:
    return create_autospec(RoleLLMClient, instance=True, spec_set=True)


@pytest.fixture
def hypothesis(
    sample_chunk_metadata: ChunkMetadata, creative_extension: CreativeExtension
) -> HypothesisSpec:
    chunk = sample_chunk_metadata
    return HypothesisSpec(
        name="liquidity_conditioned_reversal",
        factor_family=FactorFamily.REVERSAL,
        derivation_type=DerivationType.PROXY_ADAPTATION,
        source_claim=[
            SourceClaim(
                chunk_id=chunk.chunk_id,
                book=chunk.book,
                page=chunk.page,
                chapter=chunk.chapter,
                summary=chunk.mechanism_summary,
            )
        ],
        creative_extension=creative_extension,
    )


@pytest.fixture
def review() -> CriticReview:
    return CriticReview(
        decision=CriticDecision.REJECT,
        reject_reason_category=RejectReasonCategory.WEAK_PROXY,
        grounding_feedback="The original passage supports price pressure.",
        extension_feedback="Explain the proxy's economic direction.",
        actionable_suggestions=["Condition the signal on volume."],
    )


@pytest.fixture
def revision(hypothesis: HypothesisSpec) -> RevisionPlan:
    return RevisionPlan(
        decision=AgentDecision.REFINE,
        base_node_id="llm-selected-base",
        attribution_summary="The conditional signal can improve stability.",
        derivation_type=DerivationType.STRUCTURAL_TWIST,
        source_claim=hypothesis.source_claim,
        creative_extension=RevisionExtension(
            target_symptoms=[DecaySymptom.COST_EROSION],
            structural_changes="Condition reversal on a volume signal.",
            formula_latex=r"s_t \times v_t",
        ),
    )


@pytest.fixture
def experience() -> ExperienceEntry:
    return ExperienceEntry(
        entry_id="volume-lesson",
        node_id="earlier-node",
        factor_family=FactorFamily.REVERSAL,
        decay_symptoms=[DecaySymptom.SHORT_SIDE_ONLY],
        revision_type="conditioning",
        delta_fitness=0.02,
        outcome=NodeStatus.REFINED,
        lesson="Volume conditioning improved the earlier factor.",
    )


@pytest.mark.parametrize(
    ("ablation", "expected_tools"),
    [
        ("full", ["search_alpha_ideas", "search_remediation"]),
        ("no_diagnosis", ["search_alpha_ideas"]),
        ("no_evolution", ["search_alpha_ideas"]),
        ("no_rag", []),
    ],
)
def test_researcher_assembles_context_and_binds_tools(
    client: Mock,
    hypothesis: HypothesisSpec,
    review: CriticReview,
    experience: ExperienceEntry,
    ablation: str,
    expected_tools: list[str],
) -> None:
    client.complete_structured.return_value = hypothesis
    coverage = ChapterCoverage(
        exp_id="coverage-test",
        entries=[
            ChapterCoverageEntry(
                library_type=LibraryType.ALPHA_IDEA,
                book="Coverage Book",
                chapter="Crowded Chapter",
                explored_count=4,
                accepted_count=1,
                acceptance_rate=0.25,
            )
        ],
    )
    older = experience.model_copy(update={"lesson": "Low-ranking lesson", "delta_fitness": 0.0})
    config = _config(ablation)
    result = run_researcher(
        client=client,
        config=config,
        services=EvolutionServices(),
        exploration_mode="cross_synthesis",
        coverage=coverage,
        experiences=[older, *([experience] * 5)],
        pool_factor_ids=["accepted-factor-1"],
        prior_critic_feedback=[review],
    )

    client.complete_structured.assert_called_once()
    kwargs = client.complete_structured.call_args.kwargs
    assert kwargs["response_model"] is HypothesisSpec
    assert "HypothesisSpec" in kwargs["system_prompt"]
    assert [tool.name for tool in kwargs["tools"]] == expected_tools
    prompt = kwargs["user_prompt"]
    assert "Coverage Book / Crowded Chapter" in prompt
    assert "25.0%" in prompt
    assert "accepted-factor-1" in prompt
    assert prompt.count(experience.lesson) == 5
    assert older.lesson not in prompt
    assert review.extension_feedback in prompt
    assert ('"decay_symptoms"' in prompt) == config.use_6d_diagnosis
    if ablation == "no_rag":
        assert '"exploration_mode": "first_principles"' in prompt
        assert result.derivation_type == DerivationType.FIRST_PRINCIPLES
        assert result.source_claim == []
        assert hypothesis.source_claim
    else:
        assert '"exploration_mode": "cross_synthesis"' in prompt
        assert result == hypothesis


def _retrieval_result(chunk_id: str, library_type: LibraryType) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        library_type=library_type,
        book="Tool Book",
        chapter="Tool Chapter",
        page=2,
        citation="Tool Book, p. 2" if library_type == LibraryType.ALPHA_IDEA else None,
        score=0.9,
        factor_family=FactorFamily.REVERSAL,
        transferability=Transferability.DIRECT,
        mechanism_summary="Tool mechanism",
        proxy_hints=[],
        decay_symptoms=[],
    )


@pytest.mark.parametrize("builder", [build_researcher_tools, build_diagnostician_tools])
def test_rag_tools_pass_arguments_and_record_unique_citations(
    builder: Callable[..., list[ToolSpec]],
) -> None:
    idea = _retrieval_result("idea-id", LibraryType.ALPHA_IDEA)
    remedy = _retrieval_result("remedy-id", LibraryType.REMEDIATION)
    search_ideas = Mock(return_value=[idea, idea])
    search_remediation = Mock(return_value=[remedy])
    services = EvolutionServices(
        search_alpha_ideas=search_ideas, search_remediation=search_remediation
    )
    libraries: dict[str, LibraryType] = {}
    citations = ["existing-citation"]
    tools = {
        tool.name: tool
        for tool in builder(
            _config(), services, chunk_library_map=libraries, rag_citations=citations
        )
    }
    ideas = tools["search_alpha_ideas"]
    assert ideas.parameters["required"] == ["query"]
    assert ideas.parameters["properties"]["view"] == {
        "type": "string",
        "enum": ["mechanism_card", "raw_chunk"],
        "default": "mechanism_card",
    }
    assert ideas.parameters["properties"]["include_proxyable"]["default"] is True
    assert ideas.parameters["properties"]["top_k"]["default"] == 5
    assert ideas.handler({"query": "reversal"}) == [idea, idea]
    ideas.handler(
        {
            "query": "other",
            "factor_family": "reversal",
            "exclude_chapters": ["Prior Chapter"],
            "view": "raw_chunk",
            "include_proxyable": False,
            "top_k": 2,
        }
    )
    assert search_ideas.call_args_list == [
        call(
            "reversal",
            factor_family=None,
            exclude_chapters=None,
            view="mechanism_card",
            include_proxyable=True,
            top_k=5,
        ),
        call(
            "other",
            factor_family="reversal",
            exclude_chapters=["Prior Chapter"],
            view="raw_chunk",
            include_proxyable=False,
            top_k=2,
        ),
    ]

    remediation = tools["search_remediation"]
    assert set(remediation.parameters["required"]) == {"symptoms", "query"}
    assert remediation.parameters["properties"]["symptoms"] == {
        "type": "array",
        "items": {"type": "string"},
    }
    assert remediation.parameters["properties"]["top_k"]["default"] == 5
    assert remediation.handler({"symptoms": ["COST_EROSION"], "query": "turnover"}) == [remedy]
    search_remediation.assert_called_once_with(["COST_EROSION"], "turnover", top_k=5)
    assert libraries == {
        idea.chunk_id: LibraryType.ALPHA_IDEA,
        remedy.chunk_id: LibraryType.REMEDIATION,
    }
    assert citations == ["existing-citation", idea.citation, remedy.chunk_id]


def test_cards_only_tools_enforce_arguments_and_surface_model_service_failure():
    from bookalpha.utils.llm import LLMInvocationError, ToolArgumentError, _run_tool

    cfg = load_experiment_config(ROOT / "configs/codex-oauth-astra-xhigh.yaml")
    service = Mock(side_effect=TimeoutError("internal endpoint"))
    services = EvolutionServices(retrieval=cfg.rag.retrieval, search_alpha_ideas=service)
    ideas = build_researcher_tools(cfg.evolution, services)[0]
    assert ideas.parameters["properties"]["view"]["enum"] == ["mechanism_card"]
    assert ideas.parameters["properties"]["top_k"]["maximum"] == cfg.rag.retrieval.top_k
    for arguments in ({"view": "raw_chunk"}, {"top_k": 6}, {"top_k": True}, {"top_k": 0}):
        with pytest.raises(ToolArgumentError):
            ideas.handler({"query": "synthetic", **arguments})
    service.assert_not_called()
    with pytest.raises(LLMInvocationError, match="Retrieval service failed"):
        _run_tool(ideas, ideas.name, '{"query":"synthetic","top_k":3}')
    service.assert_called_once()


@pytest.mark.parametrize(
    ("idea_enabled", "remediation_enabled", "diagnosis_enabled", "expected"),
    [
        (True, True, False, []),
        (False, True, True, ["search_remediation"]),
        (True, False, True, ["search_alpha_ideas"]),
    ],
)
def test_diagnostician_tools_use_flags_independently(
    idea_enabled: bool, remediation_enabled: bool, diagnosis_enabled: bool, expected: list[str]
) -> None:
    config = _config().model_copy(
        update={
            "use_idea_rag": idea_enabled,
            "use_remediation_rag": remediation_enabled,
            "use_6d_diagnosis": diagnosis_enabled,
        }
    )
    assert [
        tool.name for tool in build_diagnostician_tools(config, EvolutionServices())
    ] == expected
    if not idea_enabled:
        assert build_researcher_tools(config, EvolutionServices()) == []


def _chapter_context(chunk: ChunkMetadata, **kwargs: list[ChunkMetadata]) -> ChapterContext:
    return ChapterContext(
        chunk_id=chunk.chunk_id,
        book=chunk.book,
        chapter=chunk.chapter,
        page=chunk.page,
        center_chunk=chunk,
        **kwargs,
    )


@pytest.mark.parametrize("ablation", ["full", "no_diagnosis", "no_evolution"])
def test_critic_prefetches_each_claim_before_single_tool_free_review(
    client: Mock,
    hypothesis: HypothesisSpec,
    review: CriticReview,
    sample_chunk_metadata: ChunkMetadata,
    ablation: str,
) -> None:
    center = sample_chunk_metadata
    previous = center.model_copy(
        update={
            "chunk_id": "before",
            "page": center.page - 1,
            "text": "Previous paragraph\nSecond line",
        }
    )
    followup = center.model_copy(update={"chunk_id": "after", "text": "Next paragraph"})
    other = center.model_copy(
        update={
            "chunk_id": "other-context",
            "book": "Remediation Book",
            "chapter": "Conditional signals",
            "page": 22,
            "text": "Another cited mechanism",
            "library_type": LibraryType.REMEDIATION,
        }
    )
    context = _chapter_context(center, previous_chunks=[previous], next_chunks=[followup])
    proposal = hypothesis.model_copy(
        update={
            "source_claim": [
                *hypothesis.source_claim,
                SourceClaim(
                    chunk_id=other.chunk_id, book=other.book, page=other.page, summary=other.text
                ),
            ]
        }
    )
    lookup = Mock(side_effect=[context, _chapter_context(other)])
    services = EvolutionServices(get_chapter_context=lookup)
    libraries: dict[str, LibraryType] = {}

    def complete(**kwargs: object) -> CriticReview:
        assert lookup.call_args_list == [
            call(center.chunk_id, window=1, include_raw_formula=True),
            call(other.chunk_id, window=1, include_raw_formula=True),
        ]
        return review.model_copy(update={"decision": CriticDecision.APPROVE})

    client.complete_structured.side_effect = complete
    result = run_critic(
        client=client,
        config=_config(ablation),
        services=services,
        proposal=proposal,
        chunk_library_map=libraries,
    )
    client.complete_structured.assert_called_once()
    kwargs = client.complete_structured.call_args.kwargs
    assert kwargs["tools"] == ()
    assert kwargs["response_model"] is CriticReview
    prompt = kwargs["user_prompt"]
    assert proposal.model_dump_json(indent=2) in prompt
    for chunk in (center, previous, followup, other):
        assert chunk.text in prompt
        assert f"{chunk.book} | {chunk.chapter} | page {chunk.page}" in prompt
    assert libraries == {center.chunk_id: center.library_type, other.chunk_id: other.library_type}
    assert result.decision == CriticDecision.APPROVE
    assert result.reject_reason_category == RejectReasonCategory.NONE


@pytest.mark.parametrize(
    ("page", "passage", "unsupported", "analogy"),
    [
        (
            168,
            "Price limits can delay price discovery.",
            "Price limits and suspensions can delay price discovery.",
            "A suspension is an analogy, not a mechanism cited from the source.",
        ),
        (
            95,
            "Monthly turnover measures market-level liquidity.",
            "An individual stock's event-day turnover measures liquidity.",
            "Use individual-stock daily turnover as a proxy, not a source claim.",
        ),
    ],
    ids=["s004-extend-price-limits", "s005-market-month-to-stock-day"],
)
def test_critic_preserves_scripted_semantic_rejection_with_correct_source_metadata(
    client: Mock,
    hypothesis: HypothesisSpec,
    review: CriticReview,
    sample_chunk_metadata: ChunkMetadata,
    page: int,
    passage: str,
    unsupported: str,
    analogy: str,
) -> None:
    center = sample_chunk_metadata.model_copy(
        update={
            "chunk_id": "price-or-turnover",
            "page": page,
            "text": passage,
        }
    )
    bad = SourceClaim(
        chunk_id=center.chunk_id,
        book=center.book,
        chapter=center.chapter,
        page=page,
        summary=unsupported,
    )
    # In the turnover case the other claim is correct and retained in both submissions.
    other = hypothesis.source_claim if page == 95 else []
    proposal = hypothesis.model_copy(update={"source_claim": [*other, bad]})
    fixed = proposal.model_copy(
        update={
            "source_claim": [*other, bad.model_copy(update={"summary": passage})],
            "creative_extension": proposal.creative_extension.model_copy(
                update={"delta_from_source": analogy}
            ),
        }
    )
    contexts = {
        chunk.chunk_id: _chapter_context(chunk) for chunk in (sample_chunk_metadata, center)
    }
    lookup = Mock(side_effect=lambda chunk_id, **kwargs: contexts[chunk_id])
    rejection = review.model_copy(
        update={
            "reject_reason_category": RejectReasonCategory.CITATION_HALLUCINATION,
            "grounding_feedback": f"Evidence does not support: {unsupported}",
            "extension_feedback": "Layer 2 passed.",
            "actionable_suggestions": [analogy],
        }
    )
    client.complete_structured.side_effect = [
        rejection,
        review.model_copy(update={"decision": CriticDecision.APPROVE}),
    ]
    for submitted, expected in ((proposal, rejection), (fixed, None)):
        result = run_critic(
            client=client,
            config=_config(),
            services=EvolutionServices(get_chapter_context=lookup),
            proposal=submitted,
        )
        args = client.complete_structured.call_args.kwargs
        assert args["tools"] == ()
        assert submitted.model_dump_json(indent=2) in args["user_prompt"]
        assert passage in args["user_prompt"]
        if expected is not None:
            assert result == expected
        else:
            assert result.decision == CriticDecision.APPROVE
    assert lookup.call_args_list == [
        call(claim.chunk_id, window=1, include_raw_formula=True)
        for claim in proposal.source_claim * 2
    ]
    assert fixed.source_claim[:-1] == other


@pytest.mark.parametrize(
    "failure", [KeyError, LookupError, ValueError, FileNotFoundError, None, " "]
)
def test_critic_intercepts_unresolvable_citation(
    client: Mock,
    hypothesis: HypothesisSpec,
    sample_chunk_metadata: ChunkMetadata,
    failure: type[Exception] | str | None,
) -> None:
    first = hypothesis.source_claim[0].model_copy(update={"chunk_id": "unresolvable-id"})
    proposal = hypothesis.model_copy(update={"source_claim": [first, *hypothesis.source_claim]})
    lookup = Mock(return_value=None)
    if isinstance(failure, type):
        lookup.side_effect = failure(first.chunk_id)
    elif failure is not None:
        lookup.return_value = _chapter_context(
            sample_chunk_metadata.model_copy(update={"text": failure})
        )
    result = run_critic(
        client=client,
        config=_config(),
        services=EvolutionServices(get_chapter_context=lookup),
        proposal=proposal,
    )
    lookup.assert_called_once_with(first.chunk_id, window=1, include_raw_formula=True)
    client.complete_structured.assert_not_called()
    assert result.decision == CriticDecision.REJECT
    assert result.reject_reason_category == RejectReasonCategory.CITATION_HALLUCINATION
    assert first.chunk_id in result.grounding_feedback
    assert result.actionable_suggestions


def test_critic_verifies_epub_chunk_without_a_print_page(
    client: Mock,
    hypothesis: HypothesisSpec,
    sample_chunk_metadata: ChunkMetadata,
    review: CriticReview,
) -> None:
    position = EpubLocation(
        source_path="book.epub", member="Text/ch.xhtml", section=1, block=3, character=1
    )
    center = sample_chunk_metadata.model_copy(update={"page": None, "epub_location": position})
    lookup = Mock(return_value=_chapter_context(center))
    services = EvolutionServices(get_chapter_context=lookup)
    result = run_critic(client=client, config=_config(), services=services, proposal=hypothesis)
    assert result.reject_reason_category == RejectReasonCategory.CITATION_HALLUCINATION
    client.complete_structured.assert_not_called()

    claim = hypothesis.source_claim[0].model_copy(update={"page": None})
    client.complete_structured.return_value = review.model_copy(
        update={"decision": CriticDecision.APPROVE}
    )
    result = run_critic(
        client=client,
        config=_config(),
        services=services,
        proposal=hypothesis.model_copy(update={"source_claim": [claim]}),
    )
    assert result.decision == CriticDecision.APPROVE
    prompt = client.complete_structured.call_args.kwargs["user_prompt"]
    assert position.label() in prompt and "page None" not in prompt


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("chunk_id", "unrelated-chunk"),
        ("book", "Different Book"),
        ("chapter", "Different Chapter"),
        ("page", 40000),
    ],
)
@pytest.mark.parametrize("target", ["claim", "context"])
def test_critic_rejects_mismatched_source_metadata(
    client: Mock,
    hypothesis: HypothesisSpec,
    sample_chunk_metadata: ChunkMetadata,
    field: str,
    invalid: str | int,
    target: str,
) -> None:
    claim = hypothesis.source_claim[0]
    context = _chapter_context(sample_chunk_metadata)
    if target == "claim":
        claim = claim.model_copy(update={field: invalid})
    else:
        context = context.model_copy(update={field: invalid})
    lookup = Mock(return_value=context)
    libraries: dict[str, LibraryType] = {}

    result = run_critic(
        client=client,
        config=_config(),
        services=EvolutionServices(get_chapter_context=lookup),
        proposal=hypothesis.model_copy(update={"source_claim": [claim]}),
        chunk_library_map=libraries,
    )

    lookup.assert_called_once_with(claim.chunk_id, window=1, include_raw_formula=True)
    client.complete_structured.assert_not_called()
    assert result.decision == CriticDecision.REJECT
    assert result.reject_reason_category == RejectReasonCategory.CITATION_HALLUCINATION
    assert claim.chunk_id in result.grounding_feedback
    assert field in result.grounding_feedback
    assert libraries == {}


def test_critic_rejects_source_derived_refinement_without_citations(
    client: Mock, revision: RevisionPlan
) -> None:
    lookup = Mock()

    result = run_critic(
        client=client,
        config=_config(),
        services=EvolutionServices(get_chapter_context=lookup),
        proposal=revision.model_copy(update={"source_claim": []}),
    )

    lookup.assert_not_called()
    client.complete_structured.assert_not_called()
    assert result.decision == CriticDecision.REJECT
    assert result.reject_reason_category == RejectReasonCategory.CITATION_HALLUCINATION
    assert "source_claim" in result.grounding_feedback


def test_critic_propagates_unimplemented_lookup(client: Mock, hypothesis: HypothesisSpec) -> None:
    lookup = Mock(side_effect=NotImplementedError("RAG not implemented"))
    with pytest.raises(NotImplementedError, match="RAG not implemented"):
        run_critic(
            client=client,
            config=_config(),
            services=EvolutionServices(get_chapter_context=lookup),
            proposal=hypothesis,
        )
    client.complete_structured.assert_not_called()


@pytest.mark.parametrize(
    ("ablation", "skip_reason"), [("full", "first_principles"), ("no_rag", "no_rag")]
)
def test_critic_skips_grounding_and_reviews_revision_against_parent(
    client: Mock, revision: RevisionPlan, review: CriticReview, ablation: str, skip_reason: str
) -> None:
    lookup = Mock(return_value=None)
    first_principles = {"source_claim": [], "derivation_type": DerivationType.FIRST_PRINCIPLES}
    proposal = revision.model_copy(update=first_principles) if ablation == "full" else revision
    client.complete_structured.return_value = review.model_copy(
        update={"reject_reason_category": RejectReasonCategory.NONE}
    )
    result = run_critic(
        client=client,
        config=_config(ablation),
        services=EvolutionServices(get_chapter_context=lookup),
        proposal=proposal,
        parent_code=FACTOR_CODE,
    )
    lookup.assert_not_called()
    client.complete_structured.assert_called_once()
    kwargs = client.complete_structured.call_args.kwargs
    assert kwargs["tools"] == ()
    prompt = kwargs["user_prompt"]
    assert f"Layer 1 skipped ({skip_reason})" in prompt
    assert "Layer 2 only" in prompt
    proposal_view = json.JSONDecoder().raw_decode(prompt.split("\n", 1)[1])[0]
    assert proposal_view == revision.model_dump(mode="json") | first_principles
    assert revision.source_claim
    assert revision.derivation_type == DerivationType.STRUCTURAL_TWIST
    assert FACTOR_CODE in prompt
    assert result.reject_reason_category == RejectReasonCategory.LOGIC_FLAW


@pytest.mark.parametrize(
    "text",
    [
        f"  {FACTOR_CODE}\n\n",
        f"Here it is:\n```python\n{FACTOR_CODE}\n```\n",
        f"```py\n{FACTOR_CODE}\n```",
        f"```\n{FACTOR_CODE}\n```",
        f"```python\nimport pandas as pd\n```\n```\n{FACTOR_CODE}\n```",
        f"```python\n# def compute_factor(df)\n```\n```python\n{FACTOR_CODE}\n```",
        f"```python\ndef compute_factor(df):\n    return (\n```\n```python\n{FACTOR_CODE}\n```",
        f'```json\n{{"signature": "def compute_factor(df)"}}\n```\n```Python\n{FACTOR_CODE}\n```',
    ],
)
def test_extract_factor_code(text: str) -> None:
    assert extract_factor_code(text) == FACTOR_CODE


def test_extract_factor_code_keeps_inline_backticks_in_docstrings() -> None:
    code = 'def compute_factor(df):\n    """Example: ```df[\'vwap\']```"""\n    return df["vwap"]'
    assert extract_factor_code(f"```python\n{code}\n```") == code


def test_extract_factor_code_keeps_syntax_errors_for_sandbox_feedback() -> None:
    code = "def compute_factor(df):\n    return ("
    assert extract_factor_code(f"```python\n{code}\n```") == code


@pytest.mark.parametrize(
    "code",
    [
        "# def compute_factor(df)",
        '"""Example:\ndef compute_factor(df):\n    return df\n"""',
        "def helper():\n    def compute_factor(df):\n        return df",
    ],
)
def test_extract_factor_code_rejects_code_without_module_entry_point(code: str) -> None:
    with pytest.raises(ValueError, match="compute_factor"):
        extract_factor_code(f"```python\n{code}\n```")


def test_coder_sends_sandbox_feedback_and_retries_format(
    client: Mock,
    revision: RevisionPlan,
    sample_sandbox_report: SandboxReport,
) -> None:
    report = sample_sandbox_report.model_copy(deep=True)
    report.traceback = "Traceback (most recent call last):\nRuntimeError: test failure"
    assert report.dynamic_check is not None and report.health_check is not None
    report.dynamic_check.error_message = "Truncated input produced a different signal."
    report.health_check.violations = ["Excess missing outputs."]
    failed_code = "def compute_factor(df):\n    # Prior attempt\n    return df.close.eq(df.open)"
    client.complete_text.side_effect = ["```python\npass\n```", FACTOR_CODE]

    assert (
        run_coder(
            client=client,
            proposal=revision,
            parent_code=FACTOR_CODE,
            previous_failed_code=failed_code,
            sandbox_feedback=[report],
        )
        == FACTOR_CODE
    )
    first, retry = [entry.kwargs for entry in client.complete_text.call_args_list]
    assert first["tools"] == retry["tools"] == ()
    assert "quant_ops" in first["system_prompt"]
    prompt = first["user_prompt"]
    assert revision.model_dump_json(indent=2) in prompt
    assert FACTOR_CODE in prompt
    for snippet in (
        report.traceback,
        "ValidationFailure",
        report.error_message,
        "2023-08-17",
        "Only a numeric constant changed.",
        '"constant_only_change": true',
        report.dynamic_check.error_message,
        "Excess missing outputs.",
    ):
        assert snippet and snippet in prompt
    assert retry["user_prompt"].startswith(prompt)
    assert "Format feedback" in retry["user_prompt"]
    assert "def compute_factor(df)" in retry["user_prompt"]
    assert f"Parent code\n{FACTOR_CODE}" in prompt
    assert json.loads(prompt.split("Previous failed code", 1)[1].split("\n", 1)[1]) == failed_code
    details, _ = json.JSONDecoder().raw_decode(prompt.split("Sandbox feedback from attempt 1\n")[1])
    assert details["dynamic_check"] == report.dynamic_check.model_dump(exclude={"passed", "atol"})
    assert details["health_check"] == report.health_check.model_dump(
        include={
            "violations",
            "coverage",
            "min_cross_sectional_std",
            "inf_count",
        }
    )


def test_coder_reports_overlong_source_without_echoing_it(client: Mock, hypothesis: HypothesisSpec):
    from bookalpha.sandbox.ast_checker import MAX_SOURCE

    config = _config()
    config.sandbox.min_coverage = 0.75
    too_long = "字" * (MAX_SOURCE // 3 + 1)
    client.complete_text.return_value = FACTOR_CODE
    assert (
        run_coder(client=client, config=config, proposal=hypothesis, previous_failed_code=too_long)
        == FACTOR_CODE
    )
    client.complete_text.assert_called_once()
    prompt = client.complete_text.call_args.kwargs["user_prompt"]
    assert "Previous failed code omitted:" in prompt
    assert "字" not in prompt and '"min_coverage": 0.75' in prompt


@pytest.mark.parametrize("max_format_retries", [0, 1, 2])
def test_coder_raises_after_exhausting_format_retries(
    client: Mock,
    hypothesis: HypothesisSpec,
    max_format_retries: int,
) -> None:
    client.complete_text.return_value = "```python\ndef wrong_name(df):\n    return df\n```"
    with pytest.raises(ValueError, match="compute_factor"):
        run_coder(client=client, proposal=hypothesis, max_format_retries=max_format_retries)
    assert client.complete_text.call_count == max_format_retries + 1


@pytest.mark.parametrize(
    ("ablation", "expected_tools"),
    [
        ("full", {"search_alpha_ideas", "search_remediation"}),
        ("no_rag", set()),
    ],
)
def test_diagnostician_full_view_binds_tools_by_config(
    client: Mock,
    revision: RevisionPlan,
    sample_evolution_node: EvolutionNode,
    ablation: str,
    expected_tools: set[str],
) -> None:
    client.complete_structured.return_value = revision
    node = sample_evolution_node
    assert node.diagnosis is not None
    result = run_diagnostician(
        client=client,
        config=_config(ablation),
        services=EvolutionServices(),
        current_node=node,
        best_node=node,
    )
    client.complete_structured.assert_called_once()
    kwargs = client.complete_structured.call_args.kwargs
    assert kwargs["response_model"] is RevisionPlan
    assert {tool.name for tool in kwargs["tools"]} == expected_tools
    prompt = kwargs["user_prompt"]
    view = json.JSONDecoder().raw_decode(prompt)[0]["current_node"]["diagnosis"]
    assert view == format_diagnosis_for_diagnostician(node.diagnosis, use_6d_diagnosis=True)
    assert set(view) == {
        "train",
        "valid",
        "temporal_comparison",
        "decay_symptoms",
        "novelty",
        "fitness",
        "gate",
        "evidence",
        "signal_sign",
        "sign_flipped",
        "summary",
    }
    for split in ("train", "valid"):
        assert {"temporal", "horizon", "regime", "style", "turnover_cost", "distribution"} <= set(
            view[split]
        )
    assert view["decay_symptoms"] == [symptom.value for symptom in node.diagnosis.decay_symptoms]
    assert view["gate"]["reasons"] == node.diagnosis.gate.reasons
    assert result.base_node_id == node.node_id
    assert result.creative_extension == revision.creative_extension
    if ablation == "no_rag":
        assert result.derivation_type == DerivationType.FIRST_PRINCIPLES
        assert result.source_claim == []
    else:
        assert result.derivation_type == revision.derivation_type
        assert result.source_claim == revision.source_claim


def test_diagnostician_masked_prompt_preserves_revision_schema(
    client: Mock, revision: RevisionPlan, sample_evolution_node: EvolutionNode
) -> None:
    client.complete_structured.return_value = revision
    run_diagnostician(
        client=client,
        config=_config("no_diagnosis"),
        services=EvolutionServices(),
        current_node=sample_evolution_node,
        best_node=sample_evolution_node,
    )
    system_prompt = client.complete_structured.call_args.kwargs["system_prompt"]
    extension_instruction = next(
        (line for line in system_prompt.splitlines() if "`creative_extension`" in line), ""
    )
    for field in ("RevisionExtension", "target_symptoms", "structural_changes", "formula_latex"):
        assert f"`{field}`" in extension_instruction
    assert "`[]`" in extension_instruction
    for hidden in (
        "`DecaySymptom`",
        "`decay_symptoms`",
        "`search_remediation`",
        "`search_alpha_ideas`",
    ):
        assert hidden not in system_prompt


def test_diagnostician_masks_every_node_and_keeps_revert_context(
    client: Mock,
    revision: RevisionPlan,
    sample_evolution_node: EvolutionNode,
    experience: ExperienceEntry,
    review: CriticReview,
) -> None:
    current = sample_evolution_node.model_copy(update={"fitness_score": 0.125})
    best = current.model_copy(
        update={"node_id": "best-node", "code": FACTOR_CODE, "fitness_score": 0.5}
    )
    historical = current.model_copy(update={"node_id": "historical-node"})
    assert current.diagnosis is not None
    diagnosis = current.diagnosis
    client.complete_structured.return_value = revision
    weaker = experience.model_copy(
        update={
            "lesson": "Unrelated momentum lesson",
            "factor_family": FactorFamily.MOMENTUM,
        }
    )

    result = run_diagnostician(
        client=client,
        config=_config("no_diagnosis"),
        services=EvolutionServices(),
        current_node=current,
        best_node=best,
        seed_history=[historical],
        factor_family=FactorFamily.REVERSAL,
        experiences=[experience, *([weaker] * 5)],
        prior_critic_feedback=[review],
        reverted=True,
    )
    kwargs = client.complete_structured.call_args.kwargs
    assert kwargs["tools"] == []
    user_prompt = kwargs["user_prompt"]
    prompt = kwargs["system_prompt"] + user_prompt
    for hidden in (
        '"temporal"',
        '"horizon"',
        '"regime"',
        '"style"',
        '"turnover_cost"',
        '"distribution"',
        '"temporal_comparison"',
        '"novelty"',
        '"summary"',
        '"sign_flipped"',
        '"reasons"',
        '"limit_ic_loss"',
        '"top_n_daily_turnover"',
        "gate.reasons",
        "decay_symptoms",
        *diagnosis.gate.reasons,
        *(symptom.value for symptom in diagnosis.decay_symptoms),
        experience.decay_symptoms[0].value,
        diagnosis.summary,
    ):
        assert hidden and hidden not in prompt

    context = json.JSONDecoder().raw_decode(user_prompt)[0]
    expected_view = {
        "train": {"ic": 0.03, "rank_ic": 0.035, "rank_icir": 0.33, "net_sharpe": 0.42},
        "valid": {"ic": 0.018, "rank_ic": 0.022, "rank_icir": 0.23, "net_sharpe": 0.42},
        "fitness_score": diagnosis.fitness.total_score,
        "gate_passed": False,
    }
    assert context["current_node"]["diagnosis"] == expected_view
    assert context["best_node"]["diagnosis"] == expected_view
    assert context["seed_history"][0]["diagnosis"] == expected_view
    assert context["best_node"]["node_id"] == best.node_id
    assert context["seed_history"][0]["node_id"] == historical.node_id
    assert context["reverted"] is True
    assert len(context["experiences"]) == 5
    assert context["experiences"][0]["lesson"] == experience.lesson
    for snippet in (
        best.node_id,
        FACTOR_CODE,
        "0.375",
        current.code_diff,
        review.extension_feedback,
    ):
        assert snippet and snippet in user_prompt
    assert result.base_node_id == best.node_id
    assert result.derivation_type == DerivationType.FIRST_PRINCIPLES
    assert result.source_claim == []
    assert result.creative_extension is not None and result.creative_extension.target_symptoms == []
    assert revision.creative_extension is not None and revision.creative_extension.target_symptoms


def test_diagnostician_rejects_illegal_accept(
    client: Mock,
    revision: RevisionPlan,
    sample_evolution_node: EvolutionNode,
) -> None:
    assert sample_evolution_node.diagnosis is not None
    assert not sample_evolution_node.diagnosis.gate.passed
    client.complete_structured.return_value = revision.model_copy(
        update={"decision": AgentDecision.ACCEPT}
    )
    result = run_diagnostician(
        client=client,
        config=_config(),
        services=EvolutionServices(),
        current_node=sample_evolution_node,
        best_node=sample_evolution_node,
    )
    assert result.decision == AgentDecision.ABANDON
    assert result.creative_extension is None
    assert revision.attribution_summary in result.attribution_summary
    assert "Runtime rejected ACCEPT because the gate failed" in result.attribution_summary


def test_role_module_import_is_lightweight() -> None:
    code = """
import sys

import bookalpha.agents.roles

blocked = {
    'openai', 'httpx', 'tenacity', 'langgraph', 'langchain_core', 'pandas', 'bookalpha.testing',
}
loaded = [name for name in sys.modules if any(
    name == package or name.startswith(package + '.') for package in blocked
)]
assert not loaded, loaded
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
