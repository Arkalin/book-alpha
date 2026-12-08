"""REST API tests for the BookAlpha M5 FastAPI backend."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from backend.app.main import create_app  # noqa: E402

from bookalpha.schemas import (  # noqa: E402
    BacktestSummary,
    ChapterCoverage,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    RunManifest,
    UsageSummary,
)


def _fixture_runs_dir(repo_root: Path) -> Path:
    return repo_root / "tests" / "fixtures" / "runs"


def test_list_experiments_empty_directory(tmp_path: Path) -> None:
    app = create_app(runs_dir=tmp_path / "missing_runs")

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/api/experiments")
            assert resp.status_code == 200
            assert resp.json() == []

    asyncio.run(run())


def test_v1_contract_read_endpoints_on_demo_fixture(repo_root: Path) -> None:
    app = create_app(runs_dir=_fixture_runs_dir(repo_root))

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. GET /api/experiments -> RunManifest[]
            exp_resp = await client.get("/api/experiments")
            assert exp_resp.status_code == 200
            manifests = [RunManifest.model_validate(item) for item in exp_resp.json()]
            assert [m.exp_id for m in manifests] == ["demo"]
            assert manifests[0].is_mock is True

            # 2. GET /api/experiments/{exp_id}/tree -> {nodes, edges}
            tree_resp = await client.get("/api/experiments/demo/tree")
            assert tree_resp.status_code == 200
            tree_body = tree_resp.json()
            assert set(tree_body.keys()) == {"nodes", "edges"}
            nodes = [EvolutionNode.model_validate(n) for n in tree_body["nodes"]]
            assert [n.node_id for n in nodes] == ["leak", "spread", "scaled"]
            assert tree_body["edges"] == [{"source": "spread", "target": "scaled"}]

            # 3. GET /api/experiments/{exp_id}/nodes/{node_id} -> EvolutionNode
            node_resp = await client.get("/api/experiments/demo/nodes/scaled")
            assert node_resp.status_code == 200
            node = EvolutionNode.model_validate(node_resp.json())
            assert node.node_id == "scaled"
            assert node.parent_id == "spread"
            assert node.diagnosis is not None
            assert node.diagnosis.gate.passed is True

            # 4. GET /api/experiments/{exp_id}/backtest -> BacktestSummary[]
            bt_resp = await client.get("/api/experiments/demo/backtest")
            assert bt_resp.status_code == 200
            backtests = [BacktestSummary.model_validate(b) for b in bt_resp.json()]
            assert len(backtests) == 3
            assert all(bt.test is None for bt in backtests)

            # 5. GET /api/rag/coverage/{exp_id} -> ChapterCoverage
            cov_resp = await client.get("/api/rag/coverage/demo")
            assert cov_resp.status_code == 200
            coverage = ChapterCoverage.model_validate(cov_resp.json())
            assert coverage.exp_id == "demo"
            assert len(coverage.entries) == 1

    asyncio.run(run())


def test_supplementary_read_endpoints_on_demo_fixture(repo_root: Path) -> None:
    app = create_app(runs_dir=_fixture_runs_dir(repo_root))

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            usage_resp = await client.get("/api/experiments/demo/usage")
            assert usage_resp.status_code == 200
            usage = UsageSummary.model_validate(usage_resp.json())
            assert usage.exp_id == "demo"

            mem_resp = await client.get("/api/experiments/demo/memory")
            assert mem_resp.status_code == 200
            memory = [ExperienceEntry.model_validate(m) for m in mem_resp.json()]
            assert len(memory) >= 1

            ev_resp = await client.get("/api/experiments/demo/events")
            assert ev_resp.status_code == 200
            events = [EventRecord.model_validate(e) for e in ev_resp.json()]
            assert len(events) == 7

            ov_resp = await client.get("/api/experiments/demo/overview")
            assert ov_resp.status_code == 200
            overview = ov_resp.json()
            assert overview["manifest"]["exp_id"] == "demo"
            assert overview["total_nodes"] == 3
            assert overview["accepted_count"] == 1
            assert overview["has_events"] is True
            assert overview["event_count"] == 7
            assert len(overview["backtest_highlights"]) == 3
            assert overview["novelty"]["count_with_alpha158_corr"] == 2

    asyncio.run(run())


def test_error_handling_and_path_traversal_guard(repo_root: Path, tmp_path: Path) -> None:
    app = create_app(runs_dir=_fixture_runs_dir(repo_root))

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.get("/api/experiments/nonexistent/tree")).status_code == 404
            assert (await client.get("/api/experiments/demo/nodes/missing")).status_code == 404
            assert (await client.get("/api/experiments/..%2Fsecret/tree")).status_code in {400, 404}
            assert (await client.get("/api/experiments/.hidden/tree")).status_code == 400

    asyncio.run(run())

    # Corrupt artifact returns 422 instead of 500
    bad_exp = tmp_path / "broken"
    bad_exp.mkdir()
    (bad_exp / "manifest.json").write_text(
        '{"schema_version":1,"exp_id":"broken","ablation_name":"full",'
        '"is_mock":true,"status":"completed","budget":2,"evaluated":0}',
        encoding="utf-8",
    )
    (bad_exp / "evolution_tree.jsonl").write_text("{not-json\n", encoding="utf-8")
    broken_app = create_app(runs_dir=tmp_path)

    async def run_broken() -> None:
        transport = httpx.ASGITransport(app=broken_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.get("/api/experiments/broken/tree")).status_code == 422

    asyncio.run(run_broken())
