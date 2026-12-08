"""SSE streaming, single-producer fan-out, subprocess timeout, and single-seed tests."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from backend.app.config import BackendSettings  # noqa: E402
from backend.app.demo import (  # noqa: E402
    DefaultLiveDemoRunner,
    DemoTaskManager,
    LiveExecutionError,
)
from backend.app.demo_worker import invoke_single_seed_demo, resolve_single_seed_callable  # noqa: E402
from backend.app.demo_worker import main as run_demo_worker  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.schemas import DemoCompletion, DemoRunRequest  # noqa: E402
from backend.app.store import RunStore  # noqa: E402

from bookalpha.agents import graph  # noqa: E402
from bookalpha.config import ExperimentConfig, load_experiment_config  # noqa: E402
from bookalpha.schemas import EventRecord, NodePayload, NodeStatus, RunManifest, RunPayload  # noqa: E402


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


def _split_completed(
    frames: list[dict[str, str]], *, expected: str = "completed"
) -> list[dict[str, str]]:
    assert frames[-1]["event"] == "demo_complete"
    assert DemoCompletion.model_validate_json(frames[-1]["data"]).status == expected
    assert all(frame["event"] != "demo_complete" for frame in frames[:-1])
    return frames[:-1]


class _FakeLiveRunner:
    def __init__(
        self,
        available: bool = True,
        reason: str | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._available = available
        self._reason = reason
        self._delay_seconds = delay_seconds
        self.start_count = 0
        self.topics: list[str] = []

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
        self.start_count += 1
        self.topics.append(topic)
        events = [
            EventRecord(
                event_id=f"{task_id}-1",
                exp_id=f"live-{task_id}",
                timestamp=datetime.now(UTC),
                stage="start",
                event_type="run_status",
                message=f"Starting topic: {topic}",
                payload=RunPayload(status="running", budget=max_iterations, evaluated=0),
            ),
            EventRecord(
                event_id=f"{task_id}-2",
                exp_id=f"live-{task_id}",
                timestamp=datetime.now(UTC),
                stage="decision",
                event_type="node_status",
                seed_id="seed-1",
                node_id="node-1",
                message="Accepted",
                payload=NodePayload(status=NodeStatus.ACCEPTED, evaluated=1),
            ),
            EventRecord(
                event_id=f"{task_id}-3",
                exp_id=f"live-{task_id}",
                timestamp=datetime.now(UTC),
                stage="finish",
                event_type="run_status",
                message="Completed",
                payload=RunPayload(status="completed", budget=max_iterations, evaluated=1),
            ),
        ]
        for idx, event in enumerate(events):
            if idx > 0 and self._delay_seconds > 0:
                await asyncio.sleep(self._delay_seconds)
            yield event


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

            frames = _split_completed(_parse_sse_frames(stream.text))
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
            resumed_frames = _split_completed(_parse_sse_frames(resumed.text))
            assert [frame["id"] for frame in resumed_frames] == ["event-6", "event-7"]

    asyncio.run(run())


def test_web_rejects_codex_even_when_legacy_key_is_available(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = repo_root / "configs" / "codex-oauth.yaml"
    monkeypatch.setenv("BOOKALPHA_DEMO_CONFIG", str(config_path))
    monkeypatch.setenv("LLM_API_KEY", "must-not-fallback")
    app = create_app(runs_dir=repo_root / "tests" / "fixtures" / "runs")

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            live = await client.post("/api/demo/run", json={"mode": "live"})
            assert live.status_code == 503
            assert "local BookAlpha CLI" in str(live.json())
            auto = await client.post("/api/demo/run", json={"mode": "auto"})
            assert auto.status_code == 200
            assert auto.json()["mode"] == "replay"
            assert "local BookAlpha CLI" in auto.json()["fallback_reason"]

    asyncio.run(run())
    config = load_experiment_config(config_path)
    with pytest.raises(ValueError, match="local BookAlpha CLI"):
        invoke_single_seed_demo(config, exp_id="must-not-run", topic="")


def test_single_producer_concurrent_subscribers_and_post_completion_reconnect(
    repo_root: Path,
) -> None:
    runner = _FakeLiveRunner(available=True, delay_seconds=0.04)
    app = create_app(
        runs_dir=repo_root / "tests" / "fixtures" / "runs",
        live_runner=runner,
    )

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            start = await client.post(
                "/api/demo/run",
                json={"topic": "volume reversal", "mode": "live", "max_iterations": 2},
            )
            assert start.status_code == 200
            task_id = start.json()["task_id"]

            # Concurrent subscribers attach to the single producer.
            resp1, resp2 = await asyncio.gather(
                client.get(f"/api/demo/stream/{task_id}"),
                client.get(f"/api/demo/stream/{task_id}"),
            )
            assert resp1.status_code == 200
            assert resp2.status_code == 200
            frames1 = _split_completed(_parse_sse_frames(resp1.text))
            frames2 = _split_completed(_parse_sse_frames(resp2.text))
            assert [f["id"] for f in frames1] == [f"{task_id}-1", f"{task_id}-2", f"{task_id}-3"]
            assert [f["id"] for f in frames2] == [f"{task_id}-1", f"{task_id}-2", f"{task_id}-3"]
            assert runner.start_count == 1

            # Post-completion reconnect with Last-Event-ID replays only missing tail frames.
            after_first = await client.get(
                f"/api/demo/stream/{task_id}",
                headers={"Last-Event-ID": f"{task_id}-1"},
            )
            assert [f["id"] for f in _split_completed(_parse_sse_frames(after_first.text))] == [
                f"{task_id}-2",
                f"{task_id}-3",
            ]

            after_last = await client.get(
                f"/api/demo/stream/{task_id}",
                headers={"Last-Event-ID": f"{task_id}-3"},
            )
            assert _split_completed(_parse_sse_frames(after_last.text)) == []
            assert runner.start_count == 1

    asyncio.run(run())


def test_disconnect_and_reconnect_mid_stream_uses_single_producer(repo_root: Path) -> None:
    runner = _FakeLiveRunner(available=True, delay_seconds=0.05)
    settings = BackendSettings.from_env(runs_dir=repo_root / "tests" / "fixtures" / "runs")
    manager = DemoTaskManager(RunStore(settings.runs_dir), settings, live_runner=runner)

    async def run() -> None:
        created = manager.create_task(
            DemoRunRequest(topic="liquidity shock", mode="live", max_iterations=2)
        )
        task_id = created.task_id

        # Subscriber 1 reads the first frame and disconnects mid-stream.
        sub1 = manager.stream_task(task_id)
        first = await sub1.__anext__()
        assert first["id"] == f"{task_id}-1"
        await sub1.aclose()

        # Subscriber 2 reconnects with Last-Event-ID and receives remaining events.
        remaining = [
            frame async for frame in manager.stream_task(task_id, last_event_id=f"{task_id}-1")
        ]
        assert [f["id"] for f in _split_completed(remaining)] == [f"{task_id}-2", f"{task_id}-3"]
        assert runner.start_count == 1

    asyncio.run(run())


def test_subprocess_timeout_kills_worker_before_post_timeout_write_and_falls_back(
    repo_root: Path, tmp_path: Path
) -> None:
    # Copy demo fixture into tmp_path so auto mode can fall back to replay cleanly.
    fixture_demo = repo_root / "tests" / "fixtures" / "runs" / "demo"
    target_demo = tmp_path / "demo"
    target_demo.mkdir()
    for path in fixture_demo.rglob("*"):
        rel = path.relative_to(fixture_demo)
        dest = target_demo / rel
        if path.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(path.read_bytes())

    sentinel_file = tmp_path / "post_timeout_write.txt"
    slow_script = tmp_path / "slow_worker.py"
    slow_script.write_text(
        "\n".join(
            [
                "import sys, time",
                "from pathlib import Path",
                "runs_dir = Path(sys.argv[1])",
                "exp_id = sys.argv[2]",
                "sentinel = Path(sys.argv[3])",
                "exp_dir = runs_dir / exp_id",
                "exp_dir.mkdir(parents=True, exist_ok=True)",
                "start_line = (",
                '    \'{"event_id":"live-start","exp_id":"\' + exp_id + \'",\'',
                '    \'"timestamp":"2024-01-01T00:00:00Z","stage":"start",\'',
                '    \'"event_type":"run_status","seed_id":null,"node_id":null,\'',
                '    \'"role":null,"message":"running",\'',
                '    \'"payload":{"status":"running","budget":2,"evaluated":0}}\'',
                ")",
                "(exp_dir / 'events.jsonl').write_text(start_line + '\\n', encoding='utf-8')",
                "time.sleep(0.8)",
                "sentinel.write_text('LEAKED_AFTER_TIMEOUT', encoding='utf-8')",
            ]
        ),
        encoding="utf-8",
    )

    def _build_slow_cmd(
        _cfg: Path, runs_dir: Path, exp_id: str, _topic: str, _max_iter: int
    ) -> list[str]:
        return [sys.executable, str(slow_script), str(runs_dir), exp_id, str(sentinel_file)]

    runner = DefaultLiveDemoRunner(
        repo_root / "configs" / "ablations" / "full.yaml",
        command_builder=_build_slow_cmd,
        poll_interval_seconds=0.02,
        terminate_grace_seconds=0.5,
    )
    runner.is_available = lambda: (True, None)  # type: ignore[method-assign]

    settings = BackendSettings(
        runs_dir=tmp_path,
        demo_timeout_seconds=0.25,
        default_replay_interval_ms=0,
    )
    manager = DemoTaskManager(RunStore(tmp_path), settings, live_runner=runner)

    async def run() -> None:
        created = manager.create_task(
            DemoRunRequest(
                topic="slow test",
                mode="auto",
                source_exp_id="demo",
                max_iterations=2,
                replay_interval_ms=0,
            )
        )
        assert created.mode == "live"

        frames = [frame async for frame in manager.stream_task(created.task_id)]
        parsed = [EventRecord.model_validate_json(f["data"]) for f in _split_completed(frames)]

        # Wait past the slow worker's sleep duration to confirm the subprocess is truly dead.
        await asyncio.sleep(0.9)
        assert not sentinel_file.exists(), "Worker subprocess kept writing after timeout!"

        # Auto mode must emit an explicit fallback transition and then replay all 7 demo events.
        stages = [e.stage for e in parsed]
        assert "fallback" in stages
        fallback_idx = stages.index("fallback")
        replayed_after = parsed[fallback_idx + 1 :]
        assert len(replayed_after) == 7
        assert replayed_after[-1].stage == "finish"

        task = manager.get_task(created.task_id)
        assert task.mode == "replay"
        assert task.source_exp_id == "demo"
        assert task.fallback_reason and "timed out" in task.fallback_reason.lower()

    asyncio.run(run())


@pytest.mark.parametrize("has_history", [False, True])
def test_auto_fallback_uses_only_complete_history_after_live_failure(
    tmp_path: Path, has_history: bool
) -> None:
    def record_statuses(
        exp_id: str, *statuses: Literal["running", "failed", "completed"]
    ) -> list[EventRecord]:
        path = tmp_path / exp_id
        path.mkdir()
        records = [
            EventRecord(
                event_id=f"event-{i}",
                exp_id=exp_id,
                timestamp=datetime.now(UTC),
                stage="start" if status == "running" else "finish",
                event_type="run_status",
                payload=RunPayload(status=status, budget=1, evaluated=int(status == "completed")),
            )
            for i, status in enumerate(statuses, start=1)
        ]
        manifest = RunManifest(
            exp_id=exp_id,
            ablation_name="full",
            is_mock=False,
            status=statuses[-1],
            budget=1,
            evaluated=int(statuses[-1] == "completed"),
            last_event_id=records[-1].event_id,
        )
        (path / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
        (path / "events.jsonl").write_text(
            "".join(record.model_dump_json() + "\n" for record in records), encoding="utf-8"
        )
        return records

    class InterruptedRunner:
        def is_available(self) -> tuple[bool, str | None]:
            return True, None

        async def stream(
            self,
            *,
            task_id: str,
            topic: str,
            max_iterations: int,
            runs_dir: Path,
            timeout_seconds: float,
        ) -> AsyncIterator[EventRecord]:
            del topic, max_iterations, runs_dir, timeout_seconds
            yield record_statuses(f"live-{task_id}", "running")[0]
            raise LiveExecutionError("Provider unavailable")

    record_statuses("incomplete", "running", "failed")
    # Even a manifest marked completed is not replayable if its event log is incomplete.
    truncated = record_statuses("truncated", "running", "completed")
    (tmp_path / "truncated" / "events.jsonl").write_text(
        truncated[0].model_dump_json() + "\n", encoding="utf-8"
    )
    if has_history:
        record_statuses("resumed", "running", "failed", "running", "completed")

    app = create_app(runs_dir=tmp_path, live_runner=InterruptedRunner())

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/demo/run",
                json={
                    "source_exp_id": "incomplete",
                    "replay_interval_ms": 0,
                },
            )
            task_id = response.json()["task_id"]
            stream = await client.get(f"/api/demo/stream/{task_id}")
            frames = _split_completed(
                _parse_sse_frames(stream.text), expected="completed" if has_history else "failed"
            )
            events = [EventRecord.model_validate_json(frame["data"]) for frame in frames]
            assert len({event.event_id for event in events}) == len(events)
            if has_history:
                assert events[1].stage == "fallback"
                history = events[2:]
                assert all(event.exp_id == "resumed" for event in history)
                assert [event.payload.status for event in history] == [
                    "running",
                    "failed",
                    "running",
                    "completed",
                ]
            else:
                assert [event.stage for event in events] == ["start", "error"]
                assert all(event.exp_id == f"live-{task_id}" for event in events)

    asyncio.run(run())


def test_default_runner_waits_for_the_accepted_worker_to_finish_persisting(
    repo_root: Path, tmp_path: Path
) -> None:
    topic_file = tmp_path / "captured_topic.txt"
    persisted_file = tmp_path / "persisted.txt"
    worker_script = tmp_path / "single_seed_worker.py"
    worker_script.write_text(
        "\n".join(
            [
                "import json, sys, time",
                "from pathlib import Path",
                "runs_dir = Path(sys.argv[1])",
                "exp_id = sys.argv[2]",
                "topic = sys.argv[3]",
                "topic_file = Path(sys.argv[4])",
                "persisted_file = Path(sys.argv[5])",
                "topic_file.write_text(topic, encoding='utf-8')",
                "exp_dir = runs_dir / exp_id",
                "exp_dir.mkdir(parents=True, exist_ok=True)",
                "events_path = exp_dir / 'events.jsonl'",
                "lines = [",
                "    json.dumps({",
                "        'event_id': 'e1', 'exp_id': exp_id,",
                "        'timestamp': '2024-01-01T00:00:00Z', 'stage': 'start',",
                "        'event_type': 'run_status', 'seed_id': None, 'node_id': None,",
                "        'role': None, 'message': topic,",
                "        'payload': {'status': 'running', 'budget': 3, 'evaluated': 0},",
                "    }),",
                "    json.dumps({",
                "        'event_id': 'e2', 'exp_id': exp_id,",
                "        'timestamp': '2024-01-01T00:00:01Z', 'stage': 'decision',",
                "        'event_type': 'node_status', 'seed_id': 'seed-1', 'node_id': 'n1',",
                "        'role': None, 'message': 'first round passed',",
                "        'payload': {'status': 'ACCEPTED', 'evaluated': 1},",
                "    }),",
                "]",
                "events_path.write_text('\\n'.join(lines) + '\\n', encoding='utf-8')",
                "time.sleep(0.1)",
                "end = json.loads(lines[0])",
                "end.update(event_id='e3', stage='finish',",
                "    payload={'status': 'completed', 'budget': 3, 'evaluated': 1})",
                "with events_path.open('a') as stream:",
                "    stream.write(json.dumps(end) + '\\n')",
                "time.sleep(0.1)",
                "persisted_file.write_text('completed', encoding='utf-8')",
            ]
        ),
        encoding="utf-8",
    )

    def _build_cmd(
        _cfg: Path, runs_dir: Path, exp_id: str, topic: str, _max_iter: int
    ) -> list[str]:
        return [
            sys.executable,
            str(worker_script),
            str(runs_dir),
            exp_id,
            topic,
            str(topic_file),
            str(persisted_file),
        ]

    runner = DefaultLiveDemoRunner(
        repo_root / "configs" / "ablations" / "full.yaml",
        command_builder=_build_cmd,
        poll_interval_seconds=0.02,
    )

    async def run() -> None:
        collected = [
            ev
            async for ev in runner.stream(
                task_id="single1",
                topic="intraday volume reversal",
                max_iterations=3,
                runs_dir=tmp_path,
                timeout_seconds=3.0,
            )
        ]
        assert persisted_file.read_text(encoding="utf-8") == "completed"
        assert topic_file.exists()
        assert "intraday volume reversal" in topic_file.read_text(encoding="utf-8")
        assert any(
            isinstance(e.payload, NodePayload) and e.payload.status == NodeStatus.ACCEPTED
            for e in collected
        )
        assert collected[-1].event_id == "e3"
        assert all(e.seed_id in {None, "seed-1"} for e in collected)

    asyncio.run(run())


def test_demo_worker_forwards_topic_and_bounds_to_production_target(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str | None]] = []

    def _fake_m4_single_seed(
        config: ExperimentConfig,
        *,
        exp_id: str,
        topic: str | None = None,
    ) -> Path:
        calls.append((exp_id, topic))
        assert config.evolution.budget == config.evolution.max_iter_per_seed == 2
        assert Path(config.base.paths.runs_dir) == tmp_path
        return tmp_path / exp_id

    monkeypatch.setattr(graph, "run_single_seed_demo", _fake_m4_single_seed, raising=False)
    result = run_demo_worker(
        [
            "--config",
            str(repo_root / "configs" / "ablations" / "full.yaml"),
            "--runs-dir",
            str(tmp_path),
            "--exp-id",
            "live-demo-1",
            "--topic=turnover liquidity shock",
            "--max-iterations",
            "2",
        ]
    )
    assert result == 0
    assert calls == [("live-demo-1", "turnover liquidity shock")]

    monkeypatch.delattr(graph, "run_single_seed_demo")
    with pytest.raises(NotImplementedError):
        resolve_single_seed_callable()


def test_default_runner_live_mode_timeout_raises_execution_error(
    repo_root: Path, tmp_path: Path
) -> None:
    def _sleep_cmd(
        _cfg: Path, _runs_dir: Path, _exp_id: str, _topic: str, _max_iter: int
    ) -> list[str]:
        return [sys.executable, "-c", "import time; time.sleep(2.0)"]

    runner = DefaultLiveDemoRunner(
        repo_root / "configs" / "ablations" / "full.yaml",
        command_builder=_sleep_cmd,
        poll_interval_seconds=0.02,
        terminate_grace_seconds=0.5,
    )

    async def run() -> None:
        with pytest.raises(LiveExecutionError) as exc_info:
            async for _ in runner.stream(
                task_id="t1",
                topic="timeout",
                max_iterations=1,
                runs_dir=tmp_path,
                timeout_seconds=0.15,
            ):
                pass
        assert exc_info.value.stage == "timeout"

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
            assert (await client.get("/api/demo/tasks/unknown-task")).status_code == 404

    asyncio.run(run())
