"""FastAPI entry point for the BookAlpha dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from bookalpha import __version__
from bookalpha.schemas import (
    BacktestSummary,
    ChapterCoverage,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    RunManifest,
    UsageSummary,
)

from .config import BackendSettings
from .demo import (
    DemoTaskManager,
    DemoTaskNotFoundError,
    DemoUnavailableError,
    LiveDemoRunner,
)
from .schemas import (
    DemoRunRequest,
    DemoRunResponse,
    EvolutionTreeResponse,
    ExperimentOverviewResponse,
)
from .store import (
    ArtifactCorruptError,
    ExperimentNotFoundError,
    InvalidIdentifierError,
    NodeNotFoundError,
    RunStore,
)


def _json_response(payload: Any, *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=payload)


def create_app(
    *,
    runs_dir: Path | None = None,
    live_runner: LiveDemoRunner | None = None,
) -> FastAPI:
    """Create the BookAlpha FastAPI application."""
    settings = BackendSettings.from_env(runs_dir=runs_dir)
    store = RunStore(settings.runs_dir)
    demo_manager = DemoTaskManager(store, settings, live_runner=live_runner)

    app = FastAPI(title="BookAlpha Backend", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.store = store
    app.state.demo_manager = demo_manager

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "bookalpha-backend", "version": __version__}

    @app.get("/api/experiments", response_model=list[RunManifest])
    def list_experiments() -> JSONResponse:
        manifests = store.list_experiments()
        return _json_response([m.model_dump(mode="json") for m in manifests])

    @app.get("/api/experiments/{exp_id}/overview", response_model=ExperimentOverviewResponse)
    def get_experiment_overview(exp_id: str) -> JSONResponse:
        try:
            overview = store.get_overview(exp_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json_response(overview.model_dump(mode="json"))

    @app.get("/api/experiments/{exp_id}/tree", response_model=EvolutionTreeResponse)
    def get_evolution_tree(exp_id: str) -> JSONResponse:
        try:
            tree = store.get_tree(exp_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json_response(tree.model_dump(mode="json"))

    @app.get("/api/experiments/{exp_id}/nodes/{node_id}", response_model=EvolutionNode)
    def get_evolution_node(exp_id: str, node_id: str) -> JSONResponse:
        try:
            node = store.get_node(exp_id, node_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (ExperimentNotFoundError, NodeNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json_response(node.model_dump(mode="json"))

    @app.get("/api/experiments/{exp_id}/backtest", response_model=list[BacktestSummary])
    def get_backtest(exp_id: str) -> JSONResponse:
        try:
            backtests = store.get_backtests(exp_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json_response([bt.model_dump(mode="json") for bt in backtests])

    @app.get("/api/experiments/{exp_id}/usage", response_model=UsageSummary)
    def get_usage(exp_id: str) -> JSONResponse:
        try:
            usage = store.get_usage(exp_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json_response(usage.model_dump(mode="json"))

    @app.get("/api/experiments/{exp_id}/memory", response_model=list[ExperienceEntry])
    def get_memory(exp_id: str) -> JSONResponse:
        try:
            entries = store.get_memory(exp_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json_response([entry.model_dump(mode="json") for entry in entries])

    @app.get("/api/experiments/{exp_id}/events", response_model=list[EventRecord])
    def get_events(exp_id: str) -> JSONResponse:
        try:
            events = store.get_events(exp_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json_response([event.model_dump(mode="json") for event in events])

    @app.get("/api/rag/coverage/{exp_id}", response_model=ChapterCoverage)
    def get_rag_coverage(exp_id: str) -> JSONResponse:
        try:
            coverage = store.get_coverage(exp_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json_response(coverage.model_dump(mode="json"))

    @app.post("/api/demo/run", response_model=DemoRunResponse)
    def run_demo(
        request: Annotated[DemoRunRequest | None, Body()] = None,
    ) -> JSONResponse:
        payload = request or DemoRunRequest()
        try:
            response = demo_manager.create_task(payload)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DemoUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json_response(response.model_dump(mode="json"))

    @app.get("/api/demo/stream/{task_id}")
    def stream_demo(
        task_id: str,
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
        interval_ms: Annotated[int | None, Query(ge=0, le=5000)] = None,
    ) -> EventSourceResponse:
        try:
            demo_manager.get_task(task_id)
        except DemoTaskNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return EventSourceResponse(
            demo_manager.stream_task(
                task_id,
                last_event_id=last_event_id,
                interval_ms_override=interval_ms,
            ),
            media_type="text/event-stream",
        )

    return app


app = create_app()
