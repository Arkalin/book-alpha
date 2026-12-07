"""FastAPI entry point for the BookAlpha dashboard."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from bookalpha import __version__


def _not_implemented(feature: str) -> JSONResponse:
    return JSONResponse(
        status_code=501,
        content={"detail": f"{feature} is not implemented yet (planned for M5)."},
    )


def create_app() -> FastAPI:
    app = FastAPI(title="BookAlpha Backend", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "bookalpha-backend", "version": __version__}

    @app.get("/api/experiments", status_code=501)
    def list_experiments() -> JSONResponse:
        return _not_implemented("Experiment listing")

    @app.get("/api/experiments/{exp_id}/tree", status_code=501)
    def get_evolution_tree(exp_id: str) -> JSONResponse:
        return _not_implemented("Evolution tree retrieval")

    @app.get("/api/experiments/{exp_id}/nodes/{node_id}", status_code=501)
    def get_evolution_node(exp_id: str, node_id: str) -> JSONResponse:
        return _not_implemented("Evolution node retrieval")

    @app.get("/api/experiments/{exp_id}/backtest", status_code=501)
    def get_backtest(exp_id: str) -> JSONResponse:
        return _not_implemented("Backtest retrieval")

    @app.get("/api/rag/coverage/{exp_id}", status_code=501)
    def get_rag_coverage(exp_id: str) -> JSONResponse:
        return _not_implemented("RAG coverage retrieval")

    @app.post("/api/demo/run", status_code=501)
    def run_demo() -> JSONResponse:
        return _not_implemented("Demo execution")

    @app.get("/api/demo/stream/{task_id}", status_code=501)
    def stream_demo(task_id: str) -> JSONResponse:
        return _not_implemented("Demo event streaming")

    return app


app = create_app()
