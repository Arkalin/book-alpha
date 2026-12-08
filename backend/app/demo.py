"""Live demo task registry and SSE event streaming with offline replay fallback."""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol
from uuid import uuid4

from bookalpha.agents.graph import run_evolution_loop
from bookalpha.config import load_experiment_config
from bookalpha.schemas import EventRecord, RunPayload

from .config import BackendSettings
from .schemas import DemoRunRequest, DemoRunResponse
from .store import ExperimentNotFoundError, RunStore


class DemoUnavailableError(RuntimeError):
    """Raised when neither live execution nor offline replay can be started."""


class DemoTaskNotFoundError(LookupError):
    """Raised when streaming an unknown demo task id."""


class LiveDemoRunner(Protocol):
    """Pluggable adapter for executing a real single-factor evolution stream."""

    def is_available(self) -> tuple[bool, str | None]:
        """Return whether live execution is ready and an optional reason if not."""

    def stream(
        self,
        *,
        task_id: str,
        topic: str,
        max_iterations: int,
        runs_dir: Path,
        timeout_seconds: float,
    ) -> AsyncIterator[EventRecord]:
        """Yield structured EventRecord objects as the live evolution progresses."""


class DefaultLiveDemoRunner:
    """Adapter bridging M5 SSE streaming to M4's `run_evolution_loop`."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path

    def is_available(self) -> tuple[bool, str | None]:
        if not os.environ.get("LLM_API_KEY"):
            return (
                False,
                "LLM_API_KEY is not configured; falling back to offline event replay.",
            )
        if not self.config_path.is_file():
            return (
                False,
                f"Evolution config {self.config_path.name} not found; "
                "falling back to offline event replay.",
            )
        return (True, None)

    async def stream(
        self,
        *,
        task_id: str,
        topic: str,
        max_iterations: int,
        runs_dir: Path,
        timeout_seconds: float,
    ) -> AsyncIterator[EventRecord]:
        overrides: dict[str, object] = {
            "base.paths.runs_dir": str(runs_dir),
            "evolution.budget": max_iterations,
            "evolution.max_iter_per_seed": max_iterations,
        }
        config = load_experiment_config(self.config_path, overrides=overrides)
        exp_id = f"live-{task_id}"
        events_path = runs_dir / exp_id / "events.jsonl"

        loop_task = asyncio.create_task(
            asyncio.to_thread(run_evolution_loop, config, exp_id=exp_id, resume=False)
        )
        emitted = 0
        deadline = asyncio.get_running_loop().time() + timeout_seconds

        try:
            while True:
                if events_path.is_file():
                    lines = [
                        line for line in events_path.read_bytes().splitlines() if line.strip()
                    ]
                    while emitted < len(lines):
                        yield EventRecord.model_validate_json(lines[emitted])
                        emitted += 1

                if loop_task.done():
                    await loop_task
                    if events_path.is_file():
                        lines = [
                            line for line in events_path.read_bytes().splitlines() if line.strip()
                        ]
                        while emitted < len(lines):
                            yield EventRecord.model_validate_json(lines[emitted])
                            emitted += 1
                    break

                if asyncio.get_running_loop().time() >= deadline:
                    loop_task.cancel()
                    yield EventRecord(
                        event_id=f"{task_id}-timeout",
                        exp_id=exp_id,
                        timestamp=datetime.now(UTC),
                        stage="timeout",
                        event_type="run_status",
                        message=(
                            f"Live demo timed out after {timeout_seconds:.0f}s "
                            f"(topic={topic or 'default'})."
                        ),
                        payload=RunPayload(
                            status="failed",
                            budget=max_iterations,
                            evaluated=0,
                        ),
                    )
                    break

                await asyncio.sleep(0.25)
        except NotImplementedError as exc:
            yield EventRecord(
                event_id=f"{task_id}-unimplemented",
                exp_id=exp_id,
                timestamp=datetime.now(UTC),
                stage="error",
                event_type="run_status",
                message=str(exc),
                payload=RunPayload(status="failed", budget=max_iterations, evaluated=0),
            )
        except Exception as exc:
            yield EventRecord(
                event_id=f"{task_id}-error",
                exp_id=exp_id,
                timestamp=datetime.now(UTC),
                stage="error",
                event_type="run_status",
                message=f"Live demo execution failed: {exc}",
                payload=RunPayload(status="failed", budget=max_iterations, evaluated=0),
            )


@dataclass
class DemoTask:
    task_id: str
    mode: Literal["live", "replay"]
    topic: str
    max_iterations: int
    replay_interval_ms: int
    source_exp_id: str | None = None
    fallback_reason: str | None = None


class DemoTaskManager:
    """In-memory task registry for POST /api/demo/run and GET /api/demo/stream/{task_id}."""

    def __init__(
        self,
        store: RunStore,
        settings: BackendSettings,
        *,
        live_runner: LiveDemoRunner | None = None,
        max_tasks: int = 64,
    ) -> None:
        self.store = store
        self.settings = settings
        self.live_runner: LiveDemoRunner = live_runner or DefaultLiveDemoRunner(
            settings.demo_config_path
        )
        self.max_tasks = max_tasks
        self._tasks: OrderedDict[str, DemoTask] = OrderedDict()

    def create_task(self, request: DemoRunRequest) -> DemoRunResponse:
        interval_ms = (
            request.replay_interval_ms
            if request.replay_interval_ms is not None
            else self.settings.default_replay_interval_ms
        )
        task_id = uuid4().hex[:12]

        if request.mode == "replay":
            source_exp_id = self._resolve_replay_source(request.source_exp_id)
            task = DemoTask(
                task_id=task_id,
                mode="replay",
                topic=request.topic,
                max_iterations=request.max_iterations,
                replay_interval_ms=interval_ms,
                source_exp_id=source_exp_id,
            )
        elif request.mode == "live":
            available, reason = self.live_runner.is_available()
            if not available:
                raise DemoUnavailableError(
                    reason or "Live evolution demo runner is not available."
                )
            task = DemoTask(
                task_id=task_id,
                mode="live",
                topic=request.topic,
                max_iterations=request.max_iterations,
                replay_interval_ms=interval_ms,
            )
        else:
            available, reason = self.live_runner.is_available()
            if available:
                task = DemoTask(
                    task_id=task_id,
                    mode="live",
                    topic=request.topic,
                    max_iterations=request.max_iterations,
                    replay_interval_ms=interval_ms,
                )
            else:
                source_exp_id = self._resolve_replay_source(
                    request.source_exp_id,
                    fallback_context=reason,
                )
                task = DemoTask(
                    task_id=task_id,
                    mode="replay",
                    topic=request.topic,
                    max_iterations=request.max_iterations,
                    replay_interval_ms=interval_ms,
                    source_exp_id=source_exp_id,
                    fallback_reason=reason,
                )

        self._tasks[task_id] = task
        while len(self._tasks) > self.max_tasks:
            self._tasks.popitem(last=False)

        return DemoRunResponse(
            task_id=task.task_id,
            mode=task.mode,
            source_exp_id=task.source_exp_id,
            fallback_reason=task.fallback_reason,
        )

    def get_task(self, task_id: str) -> DemoTask:
        task = self._tasks.get(task_id)
        if task is None:
            raise DemoTaskNotFoundError(f"Demo task {task_id!r} not found")
        return task

    def _resolve_replay_source(
        self,
        preferred: str | None,
        *,
        fallback_context: str | None = None,
    ) -> str:
        try:
            source_exp_id = self.store.find_replayable_exp_id(preferred)
        except ExperimentNotFoundError as exc:
            raise DemoUnavailableError(str(exc)) from exc

        if source_exp_id is None:
            prefix = f"{fallback_context} " if fallback_context else ""
            raise DemoUnavailableError(
                f"{prefix}No persisted experiment with events.jsonl found in "
                f"{self.store.runs_dir}."
            )
        return source_exp_id

    async def stream_task(
        self,
        task_id: str,
        *,
        last_event_id: str | None = None,
        interval_ms_override: int | None = None,
    ) -> AsyncIterator[dict[str, str]]:
        task = self.get_task(task_id)
        interval_ms = (
            interval_ms_override
            if interval_ms_override is not None
            else task.replay_interval_ms
        )

        if task.mode == "replay":
            assert task.source_exp_id is not None
            events = self.store.get_events(task.source_exp_id)
            start_index = 0
            if last_event_id is not None:
                for idx, event in enumerate(events):
                    if event.event_id == last_event_id:
                        start_index = idx + 1
                        break

            for offset, event in enumerate(events[start_index:]):
                if offset > 0 and interval_ms > 0:
                    await asyncio.sleep(interval_ms / 1000.0)
                yield _format_sse_frame(event)
            return

        skip_until_seen = last_event_id is not None
        async for event in self.live_runner.stream(
            task_id=task.task_id,
            topic=task.topic,
            max_iterations=task.max_iterations,
            runs_dir=self.store.runs_dir,
            timeout_seconds=self.settings.demo_timeout_seconds,
        ):
            if skip_until_seen:
                if event.event_id == last_event_id:
                    skip_until_seen = False
                continue
            yield _format_sse_frame(event)


def _format_sse_frame(event: EventRecord) -> dict[str, str]:
    return {
        "id": event.event_id,
        "event": event.event_type,
        "data": event.model_dump_json(),
    }
