"""REST API tests for the BookAlpha M5 FastAPI backend."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from backend.app.main import create_app  # noqa: E402

from bookalpha.config import load_experiment_config, save_config_snapshot  # noqa: E402
from bookalpha.rag.index import (  # noqa: E402
    RUN_INDEX_VERSION_FILE,
    IndexLayout,
    save_run_index_version,
)
from bookalpha.rag.retriever import HybridRetriever  # noqa: E402
from bookalpha.schemas import (  # noqa: E402
    BacktestSummary,
    ChapterContext,
    ChapterCoverage,
    ChunkMetadata,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    FactorFamily,
    LibraryType,
    RunManifest,
    Transferability,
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


def test_rag_chunk_endpoint_verified_and_unavailable(repo_root: Path) -> None:
    def _resolve_verified(chunk_id: str) -> ChapterContext:
        center = ChunkMetadata(
            chunk_id=chunk_id,
            library_type=LibraryType.ALPHA_IDEA,
            book="Finding Alphas",
            chapter="Ch.7 Reversal",
            page=84,
            factor_family=FactorFamily.REVERSAL,
            transferability=Transferability.DIRECT,
            has_formula=True,
            mechanism_summary="Short-term price pressure mean-reverts.",
            text=r"Temporary price pressure reverses: $$\alpha_t = -\frac{C_t - VWAP_t}{O_t}$$",
            citation="Finding Alphas, Ch.7, p. 84",
        )
        return ChapterContext(
            chunk_id=chunk_id,
            book=center.book,
            chapter=center.chapter,
            page=center.page,
            center_chunk=center,
            include_raw_formula=True,
        )

    verified_app = create_app(
        runs_dir=_fixture_runs_dir(repo_root),
        chunk_resolver=_resolve_verified,
    )
    default_app = create_app(runs_dir=_fixture_runs_dir(repo_root))

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=verified_app),
            base_url="http://testserver",
        ) as client:
            resp = await client.get("/api/rag/chunks/idea-1")
            assert resp.status_code == 200
            body = resp.json()
            assert body["available"] is True
            assert body["book"] == "Finding Alphas"
            assert body["page"] == 84
            assert body["has_formula"] is True
            assert "VWAP_t" in body["raw_text"]

            scoped = await client.get("/api/rag/chunks/idea-1?exp_id=demo")
            assert scoped.status_code == 200
            assert scoped.json() == body

            bad = await client.get("/api/rag/chunks/.invalid")
            assert bad.status_code == 400

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=default_app),
            base_url="http://testserver",
        ) as client:
            unavailable = await client.get("/api/rag/chunks/idea-1")
            assert unavailable.status_code == 200
            body = unavailable.json()
            assert body["available"] is False
            assert body["raw_text"] is None
            assert body["unavailable_reason"]

    asyncio.run(run())


def test_rag_chunk_uses_each_experiments_snapshotted_index(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    versions = {"first": "1" * 32, "second": "2" * 32}
    for exp_id, version in versions.items():
        run_dir = tmp_path / exp_id
        run_dir.mkdir()
        manifest = RunManifest(
            exp_id=exp_id,
            ablation_name="full",
            is_mock=False,
            status="completed",
            budget=1,
            evaluated=1,
        )
        (run_dir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
        cfg = load_experiment_config(
            repo_root / "configs" / "ablations" / "full.yaml",
            {
                "rag.libraries.alpha_idea_index_dir": str(run_dir / "ideas"),
                "rag.libraries.remediation_index_dir": str(run_dir / "methods"),
            },
        )
        save_config_snapshot(cfg, run_dir / "config_snapshot.yaml")
        layout = IndexLayout(cfg.rag)
        for path in layout.archives(version).values():
            path.parent.mkdir(parents=True)
            path.write_text(f"Excerpt {exp_id}", encoding="ascii")
        layout.pointer.write_text("f" * 32, encoding="ascii")
        save_run_index_version(run_dir, version)

    def load_index(self: HybridRetriever, path: Path) -> SimpleNamespace:
        exp_id = Path(self.config.libraries.alpha_idea_index_dir).parent.name
        assert path.parent.name == versions[exp_id]
        center = ChunkMetadata(
            chunk_id="shared",
            library_type=LibraryType.ALPHA_IDEA,
            book=f"Book {exp_id}",
            chapter="One",
            page=1,
            factor_family=FactorFamily.REVERSAL,
            transferability=Transferability.DIRECT,
            mechanism_summary="Test mechanism.",
            text=path.read_text(encoding="ascii"),
        )
        return SimpleNamespace(positions={center.chunk_id: 0}, chunks=[center])

    monkeypatch.setattr(HybridRetriever, "_library", load_index)
    app = create_app(runs_dir=tmp_path)

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for exp_id in ("first", "second"):
                res = await client.get("/api/rag/chunks/shared", params={"exp_id": exp_id})
                assert res.status_code == 200
                assert res.json()["raw_text"] == f"Excerpt {exp_id}"
            assert (await client.get("/api/rag/chunks/shared?exp_id=missing")).status_code == 404
            assert (await client.get("/api/rag/chunks/shared?exp_id=..")).status_code == 400

            (tmp_path / "second" / RUN_INDEX_VERSION_FILE).unlink()
            res = await client.get("/api/rag/chunks/shared?exp_id=second")
            assert res.status_code == 200
            assert not res.json()["available"]
            assert "did not record a RAG index version" in res.json()["unavailable_reason"]

            (tmp_path / "first" / "config_snapshot.yaml").unlink()
            res = await client.get("/api/rag/chunks/shared?exp_id=first")
            assert res.status_code == 200
            assert not res.json()["available"]

    asyncio.run(run())


def test_mock_rag_chunk_without_index_does_not_claim_original_text(repo_root: Path) -> None:
    app = create_app(runs_dir=_fixture_runs_dir(repo_root))

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            res = await client.get("/api/rag/chunks/idea-1?exp_id=demo")
            assert res.status_code == 200
            assert res.json()["available"] is False
            assert res.json()["raw_text"] is None
            assert "did not record a RAG index version" in res.json()["unavailable_reason"]

    asyncio.run(run())
