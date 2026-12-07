"""M5 route discovery must not trigger a real demo or require a running server."""

import asyncio
import json
from pathlib import Path

import pytest


def test_frontend_setup(repo_root: Path) -> None:
    frontend = repo_root / "frontend"
    assert (frontend / "README.md").read_text(encoding="utf-8").strip()
    manifest = frontend / "package.json"
    if manifest.exists():
        package = json.loads(manifest.read_text(encoding="utf-8"))
        assert package["scripts"]["dev"]
        assert package["scripts"]["build"]


def test_backend_routes() -> None:
    pytest.importorskip("fastapi")

    import httpx
    from backend.app.main import app

    from bookalpha import __version__

    routes = (
        ("GET", "/api/experiments"),
        ("GET", "/api/experiments/{exp_id}/tree"),
        ("GET", "/api/experiments/{exp_id}/nodes/{node_id}"),
        ("GET", "/api/experiments/{exp_id}/backtest"),
        ("GET", "/api/rag/coverage/{exp_id}"),
        ("POST", "/api/demo/run"),
        ("GET", "/api/demo/stream/{task_id}"),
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

    asyncio.run(check_routes())
    paths = app.openapi()["paths"]
    for method, path in routes:
        assert method.lower() in paths[path]
