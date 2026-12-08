"""Lightweight shared fixtures for the BookAlpha tests."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bookalpha.schemas import (
    AgentDecision,
    ASTMetrics,
    ChunkMetadata,
    CreativeExtension,
    CriticDecision,
    CriticReview,
    DecaySymptom,
    DerivationType,
    DiagnosisReport,
    DynamicCheckResult,
    EvolutionNode,
    FactorFamily,
    HealthCheckResult,
    LibraryType,
    NodeStatus,
    RejectReasonCategory,
    RevisionExtension,
    SandboxReport,
    SourceClaim,
    Transferability,
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def codex_state(repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if sys.platform not in ("darwin", "linux"):
        pytest.skip("Codex stdio integration is supported on macOS and Linux")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "codex"
    fake = repo_root / "tests" / "fixtures" / "fake_codex.py"
    executable.write_text(f"#!{sys.executable}\n" + fake.read_text())
    executable.chmod(0o700)
    state = tmp_path / "isolated"
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("BOOKALPHA_CODEX_STATE_DIR", str(state))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "unrelated"))
    return state


@pytest.fixture
def sample_chunk_metadata() -> ChunkMetadata:
    return ChunkMetadata(
        chunk_id="finding_alphas_ch07_p084_02",
        library_type=LibraryType.ALPHA_IDEA,
        book="Finding Alphas",
        chapter="Ch.7 Alpha and Reversal",
        page=84,
        factor_family=FactorFamily.REVERSAL,
        required_fields=["open", "close", "volume", "vwap"],
        unimplementable_fields=["orderbook_l2"],
        transferability=Transferability.PROXYABLE,
        proxy_hints=["Use the close-to-VWAP gap as a proxy for intraday pressure."],
        decay_symptoms=[DecaySymptom.FAST_HORIZON_DECAY, DecaySymptom.COST_EROSION],
        has_formula=True,
        mechanism_summary="Temporary price pressure can drive short-horizon reversal.",
        text=r"Raw formula: $\mathrm{close} - \mathrm{vwap}$",
        citation="Finding Alphas, Ch. 7, p. 84",
    )


@pytest.fixture
def sample_sandbox_report() -> SandboxReport:
    return SandboxReport(
        passed=False,
        runtime_seconds=0.12,
        error_type="ValidationFailure",
        error_message="Factor failed AST and truncation checks.",
        ast_metrics=ASTMetrics(
            passed=False,
            ast_nodes=41,
            max_depth=8,
            num_constants=3,
            edit_distance=1,
            constant_only_change=True,
            ast_dist_to_source=9,
            violations=["Only a numeric constant changed."],
        ),
        dynamic_check=DynamicCheckResult(
            passed=False,
            truncation_passed=False,
            perturbation_passed=True,
            sample_instruments=30,
            sample_dates=200,
            split_date="2023-08-18",
            first_divergent_date="2023-08-17",
            max_abs_diff=0.04,
        ),
        health_check=HealthCheckResult(
            passed=True,
            index_aligned=True,
            is_numeric=True,
            coverage=0.98,
            min_cross_sectional_std=0.02,
            nan_ratio=0.02,
        ),
    )


@pytest.fixture
def sample_diagnosis_report() -> DiagnosisReport:
    from bookalpha.testing import diagnosis

    return diagnosis.sample_diagnosis_report()


@pytest.fixture
def creative_extension() -> CreativeExtension:
    return CreativeExtension(
        delta_from_source="Start from the link between liquidity and price pressure.",
        economic_mechanism="Reversal is stronger where temporary price pressure is larger.",
        formula_latex=r"\mathrm{vwap}_t - \mathrm{close}_t",
        expected_failure_modes=["persistent trend"],
    )


@pytest.fixture
def sample_evolution_node(
    sample_chunk_metadata: ChunkMetadata,
    sample_diagnosis_report: DiagnosisReport,
) -> EvolutionNode:
    chunk = sample_chunk_metadata
    return EvolutionNode(
        node_id="node-3",
        seed_id="seed-1",
        parent_id="node-2",
        base_node_id="node-1",
        iteration=2,
        action=AgentDecision.REFINE,
        reverted_from="node-2",
        derivation_type=DerivationType.STRUCTURAL_TWIST,
        source_claim=[
            SourceClaim(
                chunk_id=chunk.chunk_id,
                book=chunk.book,
                page=chunk.page,
                chapter=chunk.chapter,
                summary=chunk.mechanism_summary,
            ),
        ],
        creative_extension=RevisionExtension(
            target_symptoms=[DecaySymptom.FAST_HORIZON_DECAY],
            structural_changes="Smooth the price-pressure signal with an EMA.",
            formula_latex=r"\mathrm{EMA}(s_t, 5)",
        ),
        critic_review=CriticReview(
            decision=CriticDecision.APPROVE,
            reject_reason_category=RejectReasonCategory.NONE,
            grounding_feedback="The citation supports the reversal mechanism.",
            extension_feedback="Smoothing targets the observed short half-life.",
        ),
        reject_reason_category=RejectReasonCategory.NONE,
        rag_citations=["Finding Alphas, Ch. 7, p. 84"],
        novelty_metrics=sample_diagnosis_report.novelty,
        code='def compute_factor(df):\n    return df["close"] - df["vwap"]',
        code_diff='-    return df["close"]\n+    return df["close"] - df["vwap"]',
        sandbox_report=SandboxReport(passed=True, runtime_seconds=0.08),
        diagnosis=sample_diagnosis_report,
        fitness_score=sample_diagnosis_report.fitness.total_score,
        status=NodeStatus.REVERTED,
        created_at=datetime(2025, 1, 2, 3, 4, tzinfo=UTC),
    )
