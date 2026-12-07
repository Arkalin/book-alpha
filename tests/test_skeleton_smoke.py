"""Smoke tests for BookAlpha's domain contracts and entry points."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from collections.abc import Callable
from importlib import import_module
from inspect import Parameter, signature
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

TS_OPERATOR_NAMES = (
    "ts_delay",
    "ts_delta",
    "ts_mean",
    "ts_std",
    "ts_rank",
    "ts_zscore",
    "ts_corr",
    "ts_cov",
    "ts_beta",
    "ts_skew",
    "ts_kurt",
    "ts_decay_linear",
    "ts_ema",
    "ts_ols_resid",
    "ts_max",
    "ts_min",
    "ts_argmax",
    "frac_diff",
)

CS_OPERATOR_NAMES = (
    "cs_rank",
    "cs_zscore",
    "cs_demean",
    "cs_weighted_mean",
    "cs_winsorize_mad",
    "cs_group_demean",
    "cs_group_weighted_mean",
    "cs_group_rank",
    "cs_neutralize",
    "cs_resid",
)


def _assert_unimplemented(stub: Callable[..., object]) -> None:
    required = [p for p in signature(stub).parameters.values() if p.default is Parameter.empty]
    positional = (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    args = [None for p in required if p.kind in positional]
    kwargs = {p.name: None for p in required if p.kind == Parameter.KEYWORD_ONLY}
    with pytest.raises(NotImplementedError, match=r"\S"):
        stub(*args, **kwargs)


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
    "numpy", "pandas", "scipy", "qlib", "pyqlib", "faiss", "rank_bm25", "jieba",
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


def test_quant_operator_registries() -> None:
    from bookalpha.sandbox.quant_ops import CS_OPERATORS, TS_OPERATORS

    assert len(TS_OPERATORS) == 18
    assert len(CS_OPERATORS) == 10
    assert set(TS_OPERATORS) == set(TS_OPERATOR_NAMES)
    assert set(CS_OPERATORS) == set(CS_OPERATOR_NAMES)


@pytest.mark.parametrize("name", TS_OPERATOR_NAMES + CS_OPERATOR_NAMES)
def test_quant_operator_is_exported_and_unimplemented(name: str) -> None:
    from bookalpha.sandbox import quant_ops

    assert name in quant_ops.__all__
    operator = getattr(quant_ops, name)
    assert callable(operator)
    _assert_unimplemented(operator)


@pytest.mark.parametrize(
    ("name", "parameter_names", "defaults"),
    [
        ("ts_delay", ("s", "d"), {}),
        ("ts_delta", ("s", "d"), {}),
        ("ts_beta", ("y", "x", "window"), {}),
        ("frac_diff", ("s", "d", "window"), {}),
        ("cs_weighted_mean", ("s", "weight"), {}),
        ("cs_winsorize_mad", ("s", "n"), {"n": 3.0}),
        ("cs_group_demean", ("s", "industry"), {}),
        ("cs_group_weighted_mean", ("s", "industry", "weight"), {}),
        ("cs_group_rank", ("s", "industry"), {}),
        (
            "cs_neutralize",
            ("s", "industry", "log_mcap", "extra_exposures"),
            {"extra_exposures": None},
        ),
        ("cs_resid", ("y", "x"), {}),
    ],
)
def test_quant_operator_signature(
    name: str, parameter_names: tuple[str, ...], defaults: dict[str, object]
) -> None:
    from bookalpha.sandbox import quant_ops

    parameters = signature(getattr(quant_ops, name)).parameters
    assert tuple(parameters) == parameter_names
    actual_defaults = {
        key: p.default for key, p in parameters.items() if p.default is not Parameter.empty
    }
    assert actual_defaults == defaults


@pytest.mark.parametrize(
    ("name", "parameter_names", "defaults"),
    [
        (
            "search_alpha_ideas",
            ("query", "factor_family", "exclude_chapters", "view", "include_proxyable", "top_k"),
            {
                "factor_family": None,
                "exclude_chapters": None,
                "view": "mechanism_card",
                "include_proxyable": True,
                "top_k": 5,
            },
        ),
        ("search_remediation", ("symptoms", "query", "top_k"), {"top_k": 5}),
        (
            "get_chapter_context",
            ("chunk_id", "window", "include_raw_formula"),
            {"window": 1, "include_raw_formula": True},
        ),
    ],
)
def test_rag_tool_signature_and_stub(
    name: str, parameter_names: tuple[str, ...], defaults: dict[str, object]
) -> None:
    from bookalpha.rag import tools

    tool = getattr(tools, name)
    parameters = signature(tool).parameters
    assert tuple(parameters) == parameter_names
    for key, expected in defaults.items():
        actual = parameters[key].default
        assert type(actual) is type(expected)
        assert actual == expected
    _assert_unimplemented(tool)


@pytest.mark.parametrize(
    "qualified_name",
    [
        "data.loader:prepare_qlib_dataset",
        "data.loader:load_market_data",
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
def test_domain_stub_reports_not_implemented(qualified_name: str) -> None:
    module_name, attr_path = qualified_name.split(":")
    stub = import_module(f"bookalpha.{module_name}")
    for attr in attr_path.split("."):
        stub = getattr(stub, attr)
    _assert_unimplemented(stub)


@pytest.mark.parametrize(
    ("script", "flags", "args", "milestone"),
    [
        ("prepare_data.py", ("--config",), ("--config", "configs/base.yaml"), "M1"),
        ("ingest_books.py", ("--config",), ("--config", "configs/rag.yaml"), "M2"),
        (
            "run_evolution.py",
            ("--config", "--budget", "--exp-id", "--resume"),
            ("--config", "configs/ablations/full.yaml", "--budget", "9", "--exp-id", "smoke_test"),
            "M4",
        ),
        (
            "run_ablations.py",
            ("--budget", "--configs-dir", "--runs-dir", "--resume"),
            ("--budget", "50"),
            "M6",
        ),
        (
            "evaluate_test.py",
            ("--runs-dir", "--universes"),
            ("--runs-dir", "runs/", "--universes", "csi300", "csi500"),
            "M1",
        ),
        (
            "export_report.py",
            ("--runs-dir", "--out-dir"),
            ("--runs-dir", "runs/", "--out-dir", "reports/"),
            "M6",
        ),
    ],
    ids=[
        "prepare_data",
        "ingest_books",
        "run_evolution",
        "run_ablations",
        "evaluate_test",
        "export_report",
    ],
)
def test_cli_help_and_stub(
    script: str, flags: tuple[str, ...], args: tuple[str, ...], milestone: str
) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script)]
    help_result = subprocess.run(
        [*command, "--help"], cwd=ROOT, capture_output=True, text=True, check=False, timeout=30
    )
    assert help_result.returncode == 0, help_result.stderr
    for flag in flags:
        assert flag in help_result.stdout

    run_result = subprocess.run(
        [*command, *args], cwd=ROOT, capture_output=True, text=True, check=False, timeout=30
    )
    assert run_result.returncode == 1, run_result.stderr
    assert "not yet implemented" in run_result.stderr.lower()
    assert script in run_result.stderr
    assert milestone in run_result.stderr


def test_frontend_placeholder() -> None:
    frontend = ROOT / "frontend"
    assert (frontend / "README.md").read_text(encoding="utf-8").strip()
    assert not (frontend / "package.json").exists()
    assert not (frontend / "node_modules").exists()


def test_backend_routes() -> None:
    pytest.importorskip("fastapi")

    import httpx
    from backend.app.main import app

    from bookalpha import __version__

    routes = (
        ("GET", "/api/experiments"),
        ("GET", "/api/experiments/demo_exp/tree"),
        ("GET", "/api/experiments/demo_exp/nodes/node_001"),
        ("GET", "/api/experiments/demo_exp/backtest"),
        ("GET", "/api/rag/coverage/demo_exp"),
        ("POST", "/api/demo/run"),
        ("GET", "/api/demo/stream/task_001"),
    )

    async def check_routes() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/health")
            assert response.status_code == 200
            assert response.json() == {
                "status": "ok",
                "service": "bookalpha-backend",
                "version": __version__,
            }
            for method, path in routes:
                response = await client.request(method, path)
                assert response.status_code == 501, f"{method} {path}: {response.text}"
                assert response.json()["detail"].endswith(
                    "is not implemented yet (planned for M5)."
                )

    asyncio.run(check_routes())
