"""FastAPI entry point for the BookAlpha dashboard."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any
from zipfile import BadZipFile

from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from bookalpha import __version__
from bookalpha.rag.retriever import HybridRetriever
from bookalpha.rag.tools import get_chapter_context
from bookalpha.schemas import (
    BacktestSummary,
    ChapterContext,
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
    ChunkExcerptItem,
    DemoRunRequest,
    DemoRunResponse,
    EvolutionTreeResponse,
    ExperimentOverviewResponse,
    RagChunkResponse,
)
from .store import (
    ArtifactCorruptError,
    ExperimentNotFoundError,
    InvalidIdentifierError,
    NodeNotFoundError,
    RunStore,
)

ChunkResolver = Callable[[str], ChapterContext]
_SAFE_CHUNK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,199}$")


def _json_response(payload: Any, *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=payload)


def _default_chunk_resolver(chunk_id: str) -> ChapterContext:
    return get_chapter_context(chunk_id, window=1, include_raw_formula=True)


def create_app(
    *,
    runs_dir: Path | None = None,
    live_runner: LiveDemoRunner | None = None,
    chunk_resolver: ChunkResolver | None = None,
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

    @app.get("/api/rag/chunks/{chunk_id}", response_model=RagChunkResponse)
    def get_rag_chunk(chunk_id: str, exp_id: str | None = None) -> JSONResponse:
        if not _SAFE_CHUNK_ID.fullmatch(chunk_id):
            raise HTTPException(status_code=400, detail=f"Invalid chunk_id: {chunk_id!r}")
        try:
            if chunk_resolver is not None:
                if exp_id is not None:
                    store.get_manifest(exp_id)
                context = chunk_resolver(chunk_id)
            elif exp_id is None:
                context = _default_chunk_resolver(chunk_id)
            else:
                version = store.get_rag_index_version(exp_id)
                if version is None:
                    raise LookupError(
                        "This experiment did not record a RAG index version. "
                        "Its original excerpt cannot be verified."
                    )
                snapshot = store.get_config_snapshot(exp_id)
                context = HybridRetriever(
                    snapshot.rag, snapshot.llm, index_version=version
                ).get_context(chunk_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ArtifactCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (
            NotImplementedError,
            ImportError,
            OSError,
            BadZipFile,
            LookupError,
            ValueError,
        ) as exc:
            unavailable = RagChunkResponse(
                chunk_id=chunk_id,
                available=False,
                unavailable_reason=str(exc) or "Source chunk index is unavailable.",
            )
            return _json_response(unavailable.model_dump(mode="json"))

        center = context.center_chunk
        payload = RagChunkResponse(
            chunk_id=context.chunk_id,
            available=True,
            book=center.book,
            chapter=center.chapter,
            page=center.page,
            citation=center.citation,
            mechanism_summary=center.mechanism_summary,
            raw_text=center.text,
            has_formula=center.has_formula,
            previous_chunks=[
                ChunkExcerptItem(
                    chunk_id=c.chunk_id,
                    book=c.book,
                    chapter=c.chapter,
                    page=c.page,
                    citation=c.citation,
                    mechanism_summary=c.mechanism_summary,
                    text=c.text,
                    has_formula=c.has_formula,
                )
                for c in context.previous_chunks
            ],
            next_chunks=[
                ChunkExcerptItem(
                    chunk_id=c.chunk_id,
                    book=c.book,
                    chapter=c.chapter,
                    page=c.page,
                    citation=c.citation,
                    mechanism_summary=c.mechanism_summary,
                    text=c.text,
                    has_formula=c.has_formula,
                )
                for c in context.next_chunks
            ],
        )
        return _json_response(payload.model_dump(mode="json"))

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

    @app.get("/api/demo/tasks/{task_id}", response_model=DemoRunResponse)
    def get_demo_task(task_id: str) -> JSONResponse:
        try:
            task = demo_manager.get_task(task_id)
        except DemoTaskNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _json_response(task.to_response().model_dump(mode="json"))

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
