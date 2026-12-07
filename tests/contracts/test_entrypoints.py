"""Dependency isolation and public entry points, independent of implementation status."""

import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_domain_imports_do_not_load_heavy_dependencies() -> None:
    code = """
from importlib import import_module
import sys

import bookalpha

for name in (
    "data", "data.loader",
    "rag", "rag.ingest", "rag.retriever", "rag.tools",
    "sandbox", "sandbox.quant_ops", "sandbox.ast_checker", "sandbox.runner",
    "diagnostics", "diagnostics.engine",
    "agents", "agents.graph", "agents.memory", "agents.prompts",
    "backtest", "backtest.synthesis", "backtest.runner", "backtest.stats",
    "utils", "utils.llm", "utils.usage", "utils.logging", "utils.diff",
):
    import_module(f"bookalpha.{name}")

heavy_modules = {
    "qlib", "pyqlib", "faiss", "rank_bm25", "jieba",
    "langgraph", "langchain_core", "openai", "httpx", "tenacity", "lightgbm",
    "sklearn", "statsmodels", "shap", "fastapi", "uvicorn", "sse_starlette",
    "docling", "matplotlib", "seaborn", "tabulate",
}
loaded = heavy_modules & {name.partition(".")[0] for name in sys.modules}
assert not loaded, f"Heavy dependencies loaded: {sorted(loaded)}"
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


@pytest.mark.parametrize(
    "qualified_name",
    [
        "data.loader:prepare_qlib_dataset",
        "data.loader:load_market_data",
        "data.loader:load_alpha158",
        "data.loader:compute_forward_returns",
        "data.loader:FactorDataLock.slice_dataframe",
        "rag.ingest:parse_book_pdf",
        "rag.ingest:chunk_markdown",
        "rag.ingest:distill_knowledge_card",
        "rag.ingest:build_dual_library_indexes",
        "rag.retriever:HybridRetriever.search",
        "rag.retriever:HybridRetriever.get_context",
        "sandbox.ast_checker:check_factor_ast",
        "sandbox.runner:run_dynamic_leakage_check",
        "sandbox.runner:check_output_health",
        "sandbox.runner:execute_factor_in_sandbox",
        "diagnostics.engine:FactorEvaluator.evaluate",
        "diagnostics.engine:diagnose_factor",
        "diagnostics.engine:classify_decay_symptoms",
        "diagnostics.engine:compute_fitness_score",
        "diagnostics.engine:evaluate_accept_gate",
        "agents.graph:build_evolution_graph",
        "agents.graph:run_evolution_loop",
        "agents.memory:append_evolution_node",
        "agents.memory:load_evolution_tree",
        "agents.memory:append_experience_entry",
        "agents.memory:load_experience_memory",
        "agents.memory:update_chapter_coverage",
        "agents.memory:append_event",
        "agents.prompts:get_role_prompt",
        "backtest.synthesis:synthesize_factors",
        "backtest.runner:run_qlib_backtest",
        "backtest.runner:run_alpha158_baseline",
        "backtest.stats:compute_bh_fdr",
        "backtest.stats:compute_deflated_sharpe_ratio",
        "utils.llm:create_llm_client",
        "utils.usage:record_role_usage",
        "utils.usage:save_usage_summary",
        "utils.logging:configure_logging",
        "utils.diff:compute_code_diff",
    ],
)
def test_public_entry_point_is_callable(qualified_name: str) -> None:
    module_name, attr_path = qualified_name.split(":")
    target = import_module(f"bookalpha.{module_name}")
    for attr in attr_path.split("."):
        target = getattr(target, attr)
    assert callable(target)


@pytest.mark.parametrize(
    ("script", "flags"),
    [
        ("prepare_data.py", ("--config",)),
        ("ingest_books.py", ("--config",)),
        ("run_evolution.py", ("--config", "--budget", "--exp-id", "--resume")),
        ("run_ablations.py", ("--budget", "--configs-dir", "--runs-dir", "--resume")),
        ("evaluate_test.py", ("--runs-dir", "--universes")),
        ("export_report.py", ("--runs-dir", "--out-dir")),
    ],
)
def test_cli_help(script: str, flags: tuple[str, ...]) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script)]
    help_result = subprocess.run(
        [*command, "--help"], cwd=ROOT, capture_output=True, text=True, check=False, timeout=30
    )
    assert help_result.returncode == 0, help_result.stderr
    for flag in flags:
        assert flag in help_result.stdout
