"""SSE streaming, Last-Event-ID resume, and fallback replay tests for M5."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from backend.app.main import create_app  # noqa: E402

from bookalpha.schemas import EventRecord, RunPayload  # noqa: E402


def _parse_sse_frames(body: str) -> list[dict[str, str]]:
    frames: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for raw_line in body.replace("\r\n", "\n").split("\n"):
        if not raw_line.strip():
            if current:
                frames.append(current)
                current = {}
            continue
        if ":" in raw_line:
            key, value = raw_line.split(":", 1)
            current[key.strip()] = value.lstrip()
    if current:
        frames.append(current)
    return frames


class _FakeLiveRunner:
    def __init__(self, available: bool = True, reason: str | None = None) -> None:
        self._available = available
        self._reason = reason

    def is_available(self) -> tuple[bool, str | None]:
        return (self._available, self._reason)

    async def stream(
        self,
        *,
        task_id: str,
        topic: str,
        max_iterations: int,
        runs_dir: Path,
        timeout_seconds: float,
    ) -> AsyncIterator[EventRecord]:
        del runs_dir, timeout_seconds
        yield EventRecord(
            event_id=f"{task_id}-1",
            exp_id=f"live-{task_id}",
            timestamp=datetime.now(UTC),
            stage="start",
            event_type="run_status",
            message=f"Starting topic: {topic}",
            payload=RunPayload(status="running", budget=max_iterations, evaluated=0),
        )
        yield EventRecord(
            event_id=f"{task_id}-2",
            exp_id=f"live-{task_id}",
            timestamp=datetime.now(UTC),
            stage="finish",
            event_type="run_status",
            message="Completed",
            payload=RunPayload(status="completed", budget=max_iterations, evaluated=1),
        )


def test_demo_auto_falls_back_to_replay_and_streams_valid_sse(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    app = create_app(runs_dir=repo_root / "tests" / "fixtures" / "runs")

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            start = await client.post("/api/demo/run")
            assert start.status_code == 200
            body = start.json()
            assert isinstance(body["task_id"], str) and body["task_id"]
            assert body["mode"] == "replay"
            assert body["source_exp_id"] == "demo"
            assert body["fallback_reason"]

            stream = await client.get(f"/api/demo/stream/{body['task_id']}?interval_ms=0")
            assert stream.status_code == 200
            assert "text/event-stream" in stream.headers["content-type"]

            frames = _parse_sse_frames(stream.text)
            assert len(frames) == 7
            assert frames[0]["id"] == "event-1"
            assert frames[0]["event"] == "run_status"
            first_event = EventRecord.model_validate_json(frames[0]["data"])
            assert first_event.stage == "start"
            assert frames[-1]["id"] == "event-7"

            # Verify Last-Event-ID resumes strictly after event-5
            resumed = await client.get(
                f"/api/demo/stream/{body['task_id']}?interval_ms=0",
                headers={"Last-Event-ID": "event-5"},
            )
            assert resumed.status_code == 200
            resumed_frames = _parse_sse_frames(resumed.text)
            assert [frame["id"] for frame in resumed_frames] == ["event-6", "event-7"]

    asyncio.run(run())


def test_demo_live_mode_with_injected_runner(repo_root: Path) -> None:
    app = create_app(
        runs_dir=repo_root / "tests" / "fixtures" / "runs",
        live_runner=_FakeLiveRunner(available=True),
    )

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            start = await client.post(
                "/api/demo/run",
                json={"topic": "volume reversal", "mode": "live", "max_iterations": 2},
            )
            assert start.status_code == 200
            body = start.json()
            assert body["mode"] == "live"
            assert body["fallback_reason"] is None

            stream = await client.get(f"/api/demo/stream/{body['task_id']}")
            assert stream.status_code == 200
            frames = _parse_sse_frames(stream.text)
            assert len(frames) == 2
            parsed = [EventRecord.model_validate_json(frame["data"]) for frame in frames]
            assert parsed[0].message == "Starting topic: volume reversal"
            assert parsed[1].stage == "finish"

    asyncio.run(run())


def test_demo_live_unavailable_and_unknown_task_errors(tmp_path: Path) -> None:
    app = create_app(
        runs_dir=tmp_path,
        live_runner=_FakeLiveRunner(available=False, reason="No API key"),
    )

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.post("/api/demo/run", json={"mode": "live"})).status_code == 503
            assert (await client.post("/api/demo/run", json={"mode": "auto"})).status_code == 503
            assert (await client.get("/api/demo/stream/unknown-task")).status_code == 404

    asyncio.run(run())
