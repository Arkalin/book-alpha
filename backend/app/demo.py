"""Live demo task registry, single-producer SSE fan-out, and subprocess isolation."""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol
from uuid import uuid4

from bookalpha.schemas import EventRecord, NodePayload, NodeStatus, RunPayload

from .config import BackendSettings
from .schemas import DemoRunRequest, DemoRunResponse
from .store import ExperimentNotFoundError, RunStore

_SUBPROCESS_NOT_IMPLEMENTED_EXIT_CODE = 78


class DemoUnavailableError(RuntimeError):
    """Raised when neither live execution nor offline replay can be started."""


class DemoTaskNotFoundError(LookupError):
    """Raised when streaming an unknown demo task id."""


class LiveExecutionError(RuntimeError):
    """Raised by a live runner when execution times out or fails before completion."""

    def __init__(self, message: str, *, stage: str = "error") -> None:
        super().__init__(message)
        self.stage = stage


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


WorkerCommandBuilder = Callable[[Path, Path, str, str, int], list[str]]


async def _terminate_subprocess(
    proc: asyncio.subprocess.Process,
    *,
    grace_seconds: float = 2.0,
) -> None:
    """Stop a subprocess and wait until the OS confirms it has exited."""
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=grace_seconds)
        return
    except TimeoutError:
        pass
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    await proc.wait()


def _read_new_events(events_path: Path, emitted: int) -> list[EventRecord]:
    if not events_path.is_file():
        return []
    lines = [line for line in events_path.read_bytes().splitlines() if line.strip()]
    if emitted >= len(lines):
        return []
    return [EventRecord.model_validate_json(line) for line in lines[emitted:]]


class DefaultLiveDemoRunner:
    """Subprocess-isolated adapter bridging M5 SSE streaming to single-seed M4 execution."""

    def __init__(
        self,
        config_path: Path,
        *,
        runner_target: str | None = None,
        command_builder: WorkerCommandBuilder | None = None,
        poll_interval_seconds: float = 0.05,
        terminate_grace_seconds: float = 2.0,
    ) -> None:
        self.config_path = config_path
        self.runner_target = runner_target
        self.command_builder = command_builder
        self.poll_interval_seconds = poll_interval_seconds
        self.terminate_grace_seconds = terminate_grace_seconds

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

    def _build_command(
        self,
        *,
        runs_dir: Path,
        exp_id: str,
        topic: str,
        max_iterations: int,
    ) -> list[str]:
        if self.command_builder is not None:
            return self.command_builder(
                self.config_path, runs_dir, exp_id, topic, max_iterations
            )
        cmd = [
            sys.executable,
            "-m",
            "backend.app.demo_worker",
            "--config",
            str(self.config_path),
            "--runs-dir",
            str(runs_dir),
            "--exp-id",
            exp_id,
            "--topic",
            topic,
            "--max-iterations",
            str(max_iterations),
        ]
        if self.runner_target:
            cmd.extend(["--runner-target", self.runner_target])
        return cmd

    async def stream(
        self,
        *,
        task_id: str,
        topic: str,
        max_iterations: int,
        runs_dir: Path,
        timeout_seconds: float,
    ) -> AsyncIterator[EventRecord]:
        exp_id = f"live-{task_id}"
        events_path = runs_dir / exp_id / "events.jsonl"
        cmd = self._build_command(
            runs_dir=runs_dir,
            exp_id=exp_id,
            topic=topic,
            max_iterations=max_iterations,
        )

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "BOOKALPHA_DEMO_TOPIC": topic},
        )

        emitted = 0
        first_seed_id: str | None = None
        last_evaluated = 0
        saw_finish = False
        deadline = asyncio.get_running_loop().time() + timeout_seconds

        try:
            while True:
                new_events = _read_new_events(events_path, emitted)
                for event in new_events:
                    emitted += 1
                    if event.seed_id is not None and first_seed_id is None:
                        first_seed_id = event.seed_id

                    # Guard single-seed semantics: never open a second seed in demo mode.
                    if (
                        first_seed_id is not None
                        and event.seed_id is not None
                        and event.seed_id != first_seed_id
                    ):
                        await _terminate_subprocess(
                            proc, grace_seconds=self.terminate_grace_seconds
                        )
                        if not saw_finish:
                            saw_finish = True
                            yield EventRecord(
                                event_id=f"{task_id}-single-seed-finish",
                                exp_id=exp_id,
                                timestamp=datetime.now(UTC),
                                stage="finish",
                                event_type="run_status",
                                message="Single-seed demo completed.",
                                payload=RunPayload(
                                    status="completed",
                                    budget=max_iterations,
                                    evaluated=min(last_evaluated, max_iterations),
                                ),
                            )
                        return

                    if isinstance(event.payload, NodePayload):
                        last_evaluated = event.payload.evaluated
                    elif isinstance(event.payload, RunPayload):
                        last_evaluated = event.payload.evaluated
                        if event.stage == "finish" or event.payload.status in {
                            "completed",
                            "failed",
                        }:
                            saw_finish = True

                    yield event

                    # Stop immediately once the first seed achieves ACCEPTED in demo mode.
                    if (
                        isinstance(event.payload, NodePayload)
                        and event.payload.status == NodeStatus.ACCEPTED
                    ):
                        await _terminate_subprocess(
                            proc, grace_seconds=self.terminate_grace_seconds
                        )
                        if not saw_finish:
                            saw_finish = True
                            yield EventRecord(
                                event_id=f"{task_id}-accepted-finish",
                                exp_id=exp_id,
                                timestamp=datetime.now(UTC),
                                stage="finish",
                                event_type="run_status",
                                seed_id=first_seed_id,
                                node_id=event.node_id,
                                message=(
                                    f"Single-seed demo accepted factor {event.node_id} "
                                    f"(topic={topic or 'default'})."
                                ),
                                payload=RunPayload(
                                    status="completed",
                                    budget=max_iterations,
                                    evaluated=min(last_evaluated, max_iterations),
                                ),
                            )
                        return

                if proc.returncode is not None:
                    # Flush any events persisted right before process exit.
                    for event in _read_new_events(events_path, emitted):
                        emitted += 1
                        if (
                            first_seed_id is not None
                            and event.seed_id is not None
                            and event.seed_id != first_seed_id
                        ):
                            break
                        if isinstance(event.payload, RunPayload) and event.payload.status in {
                            "completed",
                            "failed",
                        }:
                            saw_finish = True
                        yield event

                    stderr_bytes = await proc.stderr.read() if proc.stderr is not None else b""
                    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()

                    if proc.returncode == _SUBPROCESS_NOT_IMPLEMENTED_EXIT_CODE:
                        raise LiveExecutionError(
                            stderr_text or "Live evolution worker is not implemented yet.",
                            stage="error",
                        )
                    if proc.returncode != 0:
                        raise LiveExecutionError(
                            stderr_text
                            or f"Live demo worker exited with status {proc.returncode}.",
                            stage="error",
                        )
                    return

                if asyncio.get_running_loop().time() >= deadline:
                    await _terminate_subprocess(
                        proc, grace_seconds=self.terminate_grace_seconds
                    )
                    raise LiveExecutionError(
                        f"Live demo timed out after {timeout_seconds:.1f}s "
                        f"(topic={topic or 'default'}).",
                        stage="timeout",
                    )

                await asyncio.sleep(self.poll_interval_seconds)
        finally:
            await _terminate_subprocess(proc, grace_seconds=self.terminate_grace_seconds)


@dataclass
class DemoTask:
    """Single-producer task state shared safely across all SSE subscribers."""

    task_id: str
    requested_mode: Literal["auto", "live", "replay"]
    mode: Literal["live", "replay"]
    topic: str
    max_iterations: int
    replay_interval_ms: int
    source_exp_id: str | None = None
    fallback_reason: str | None = None
    events: list[EventRecord] = field(default_factory=list)
    done: bool = False
    producer_started: bool = False
    producer_task: asyncio.Task[None] | None = None
    condition: asyncio.Condition | None = None

    def get_condition(self) -> asyncio.Condition:
        if self.condition is None:
            self.condition = asyncio.Condition()
        return self.condition

    def to_response(self) -> DemoRunResponse:
        return DemoRunResponse(
            task_id=self.task_id,
            mode=self.mode,
            source_exp_id=self.source_exp_id,
            fallback_reason=self.fallback_reason,
        )


class DemoTaskManager:
    """Single-producer, multi-subscriber registry for /api/demo/run and /api/demo/stream."""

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
                requested_mode="replay",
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
                requested_mode="live",
                mode="live",
                topic=request.topic,
                max_iterations=request.max_iterations,
                replay_interval_ms=interval_ms,
                source_exp_id=request.source_exp_id,
            )
        else:
            available, reason = self.live_runner.is_available()
            if available:
                task = DemoTask(
                    task_id=task_id,
                    requested_mode="auto",
                    mode="live",
                    topic=request.topic,
                    max_iterations=request.max_iterations,
                    replay_interval_ms=interval_ms,
                    source_exp_id=request.source_exp_id,
                )
            else:
                source_exp_id = self._resolve_replay_source(
                    request.source_exp_id,
                    fallback_context=reason,
                )
                task = DemoTask(
                    task_id=task_id,
                    requested_mode="auto",
                    mode="replay",
                    topic=request.topic,
                    max_iterations=request.max_iterations,
                    replay_interval_ms=interval_ms,
                    source_exp_id=source_exp_id,
                    fallback_reason=reason,
                )

        self._tasks[task_id] = task
        while len(self._tasks) > self.max_tasks:
            _, evicted = self._tasks.popitem(last=False)
            if evicted.producer_task is not None and not evicted.producer_task.done():
                evicted.producer_task.cancel()

        return task.to_response()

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

    async def _append_event(self, task: DemoTask, event: EventRecord) -> None:
        cond = task.get_condition()
        async with cond:
            task.events.append(event)
            cond.notify_all()

    async def _mark_done(self, task: DemoTask) -> None:
        cond = task.get_condition()
        async with cond:
            task.done = True
            cond.notify_all()

    def _ensure_producer_started(self, task: DemoTask) -> None:
        if task.producer_started:
            return
        task.producer_started = True
        task.get_condition()
        task.producer_task = asyncio.create_task(self._run_producer(task))

    async def _run_producer(self, task: DemoTask) -> None:
        try:
            if task.mode == "replay":
                assert task.source_exp_id is not None
                for event in self.store.get_events(task.source_exp_id):
                    await self._append_event(task, event)
                return

            await self._run_live_producer(task)
        finally:
            await self._mark_done(task)

    async def _run_live_producer(self, task: DemoTask) -> None:
        exp_id = f"live-{task.task_id}"
        timeout_seconds = self.settings.demo_timeout_seconds
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        last_evaluated = 0
        failure_stage: str | None = None
        failure_reason: str | None = None

        stream_iter = self.live_runner.stream(
            task_id=task.task_id,
            topic=task.topic,
            max_iterations=task.max_iterations,
            runs_dir=self.store.runs_dir,
            timeout_seconds=timeout_seconds,
        )

        try:
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    failure_stage = "timeout"
                    failure_reason = (
                        f"Live demo timed out after {timeout_seconds:.1f}s "
                        f"(topic={task.topic or 'default'})."
                    )
                    break

                try:
                    event = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    failure_stage = "timeout"
                    failure_reason = (
                        f"Live demo timed out after {timeout_seconds:.1f}s "
                        f"(topic={task.topic or 'default'})."
                    )
                    break
                except LiveExecutionError as exc:
                    failure_stage = exc.stage
                    failure_reason = str(exc)
                    break
                except Exception as exc:
                    failure_stage = "error"
                    failure_reason = f"Live demo execution failed: {exc}"
                    break

                if isinstance(event.payload, (NodePayload, RunPayload)):
                    last_evaluated = event.payload.evaluated

                # In auto mode, intercept a live failure/timeout event so we can stop the runner
                # and transition cleanly to offline replay before closing the stream.
                if (
                    task.requested_mode == "auto"
                    and isinstance(event.payload, RunPayload)
                    and event.payload.status == "failed"
                ):
                    failure_stage = event.stage or "error"
                    failure_reason = event.message or "Live demo failed."
                    break

                await self._append_event(task, event)
        finally:
            # Always close the live runner generator (terminating and waiting on any subprocess)
            # before emitting fallback or terminal frames.
            aclose = getattr(stream_iter, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()

        if failure_reason is None:
            return

        if task.requested_mode == "auto":
            fallback_exp_id: str | None = None
            with contextlib.suppress(ExperimentNotFoundError):
                fallback_exp_id = self.store.find_replayable_exp_id(task.source_exp_id)

            if fallback_exp_id is not None:
                task.mode = "replay"
                task.source_exp_id = fallback_exp_id
                task.fallback_reason = failure_reason

                await self._append_event(
                    task,
                    EventRecord(
                        event_id=f"{task.task_id}-fallback",
                        exp_id=exp_id,
                        timestamp=datetime.now(UTC),
                        stage="fallback",
                        event_type="run_status",
                        message=(
                            f"{failure_reason} Live worker stopped; switched to offline "
                            f"replay ({fallback_exp_id})."
                        ),
                        payload=RunPayload(
                            status="paused",
                            budget=task.max_iterations,
                            evaluated=min(last_evaluated, task.max_iterations),
                        ),
                    ),
                )

                seen_ids = {ev.event_id for ev in task.events}
                replay_events = self.store.get_events(fallback_exp_id)
                for offset, replay_event in enumerate(replay_events):
                    if offset > 0 and task.replay_interval_ms > 0:
                        await asyncio.sleep(task.replay_interval_ms / 1000.0)
                    emitted_event = (
                        replay_event
                        if replay_event.event_id not in seen_ids
                        else replay_event.model_copy(
                            update={"event_id": f"{task.task_id}-replay-{replay_event.event_id}"}
                        )
                    )
                    seen_ids.add(emitted_event.event_id)
                    await self._append_event(task, emitted_event)
                return

        await self._append_event(
            task,
            EventRecord(
                event_id=f"{task.task_id}-{failure_stage or 'error'}",
                exp_id=exp_id,
                timestamp=datetime.now(UTC),
                stage=failure_stage or "error",
                event_type="run_status",
                message=failure_reason,
                payload=RunPayload(
                    status="failed",
                    budget=task.max_iterations,
                    evaluated=min(last_evaluated, task.max_iterations),
                ),
            ),
        )

    async def stream_task(
        self,
        task_id: str,
        *,
        last_event_id: str | None = None,
        interval_ms_override: int | None = None,
    ) -> AsyncIterator[dict[str, str]]:
        task = self.get_task(task_id)
        self._ensure_producer_started(task)

        interval_ms = (
            interval_ms_override
            if interval_ms_override is not None
            else task.replay_interval_ms
        )
        cond = task.get_condition()
        cursor = 0
        resolved_cursor = last_event_id is None
        emitted_count = 0

        while True:
            async with cond:
                if not resolved_cursor:
                    for idx, event in enumerate(task.events):
                        if event.event_id == last_event_id:
                            cursor = idx + 1
                            resolved_cursor = True
                            break
                    if not resolved_cursor:
                        if task.done:
                            # Unknown Last-Event-ID on a finished stream: start from beginning.
                            cursor = 0
                            resolved_cursor = True
                        else:
                            await cond.wait()
                            continue

                if cursor < len(task.events):
                    batch = task.events[cursor:]
                    cursor = len(task.events)
                elif task.done:
                    break
                else:
                    await cond.wait()
                    continue

            for event in batch:
                if (
                    task.requested_mode == "replay"
                    and emitted_count > 0
                    and interval_ms > 0
                ):
                    await asyncio.sleep(interval_ms / 1000.0)
                emitted_count += 1
                yield _format_sse_frame(event)


def _format_sse_frame(event: EventRecord) -> dict[str, str]:
    return {
        "id": event.event_id,
        "event": event.event_type,
        "data": event.model_dump_json(),
    }
