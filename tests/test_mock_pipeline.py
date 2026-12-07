"""Offline M1-M4 loop and M5/M6 playback, including the checked-in demonstration."""

import json
from pathlib import Path
from shutil import copytree

import pytest
from pydantic import ValidationError

from bookalpha.config import load_experiment_config
from bookalpha.schemas import BacktestSummary, EventRecord, NodeStatus, RunManifest, SynthesisMode
from bookalpha.testing import demo, rag
from bookalpha.testing.replay import DemoRun

FIXTURE = Path(__file__).parent / "fixtures" / "runs" / "demo"


def test_demo_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "not-for-the-snapshot")
    path = demo.build_demo(tmp_path)
    run = DemoRun.load(path)
    assert run == DemoRun.load(FIXTURE)
    snapshot = path / "config_snapshot.yaml"
    assert "not-for-the-snapshot" not in snapshot.read_text()
    saved = load_experiment_config(snapshot)
    assert saved.evolution.budget == run.manifest.budget == 2
    assert Path(saved.base.paths.runs_dir) == tmp_path
    fixture_config = load_experiment_config(FIXTURE / "config_snapshot.yaml")
    assert fixture_config.evolution.budget == 2
    assert Path(fixture_config.base.paths.runs_dir).resolve() == FIXTURE.parent.resolve()
    assert run.manifest.is_mock and run.manifest.status == "completed"
    failed, spread, scaled = run.nodes
    assert failed.status == NodeStatus.SANDBOX_FAILED and failed.diagnosis is None
    assert failed.sandbox_report.error_type == "Lookahead"
    assert spread.status == NodeStatus.REFINED and not spread.diagnosis.gate.passed
    assert scaled.status == NodeStatus.ACCEPTED and scaled.diagnosis.gate.passed
    assert scaled.parent_id == scaled.base_node_id == spread.node_id
    assert scaled.code_diff and len(scaled.rag_citations) == 2
    assert scaled.source_claim[0].chunk_id == rag.search_alpha_ideas("pressure")[0].chunk_id
    assert run.memory[0].node_id == scaled.node_id and run.memory[0].delta_fitness > 0
    assert run.coverage.entries[0].accepted_count == 1
    assert run.usage.total_requests == 0
    assert [e.payload.evaluated for e in run.events if e.event_type == "node_status"] == [0, 1, 2]
    assert sum(n.diagnosis is not None for n in run.nodes) == run.manifest.evaluated
    assert run.events[-1].payload.status == "completed"
    for frame, event in zip(run.sse(), run.events, strict=True):
        prefix, data = frame.split("\ndata: ", 1)
        assert prefix == f"id: {event.event_id}\nevent: {event.event_type}"
        assert data.endswith("\n\n") and EventRecord.model_validate_json(data) == event
    assert {b.synthesis_mode for b in run.backtests} == {
        SynthesisMode.EQUAL_WEIGHT,
        SynthesisMode.LIGHTGBM,
        SynthesisMode.ALPHA158_INCREMENTAL,
    }
    for summary in run.backtests:
        assert summary.test is None and summary.factor_ids == [scaled.node_id]
        assert {p.split for p in summary.daily} == {"train", "valid"}
        assert all(p.trading_date.year < 2024 for p in summary.daily)
    with pytest.raises(FileExistsError):
        demo.build_demo(tmp_path)
    assert DemoRun.load(path) == run


def test_replace_service_and_call_from_experiment_driver(tmp_path, monkeypatch):
    config = load_experiment_config(
        "configs/ablations/full.yaml",
        {
            "evolution.budget": 2,
            "base.paths.runs_dir": str(tmp_path),
        },
    )
    custom = rag.search_alpha_ideas("pressure")[0]
    custom.mechanism_summary = "Injected synthetic mechanism"
    monkeypatch.setattr(demo.rag, "search_alpha_ideas", lambda query: [custom])
    path = demo.run_evolution_loop(config, exp_id="alternative")
    run = DemoRun.load(path)
    assert run.nodes[-1].source_claim[0].summary == custom.mechanism_summary
    assert run.manifest.exp_id == "alternative"
    with pytest.raises(ValueError):
        demo.run_evolution_loop(config, exp_id="../escape")


@pytest.mark.parametrize("universe", ["../../other/artifact", "absolute", r"..\other", "..", ""])
def test_unsafe_universe_rejected_before_writing(tmp_path, universe):
    other = tmp_path / "other"
    other.mkdir()
    sentinel = other / "artifact_equal_weight.json"
    sentinel.write_text("existing")
    if universe == "absolute":
        universe = str(other / "artifact")
    config = load_experiment_config(
        "configs/ablations/full.yaml",
        {
            "evolution.budget": 2,
            "base.paths.runs_dir": str(tmp_path),
            "base.universe.primary": universe,
        },
    )
    with pytest.raises(ValueError, match="universe"):
        demo.run_evolution_loop(config, exp_id="demo")
    assert not (tmp_path / "demo").exists()
    assert sentinel.read_text() == "existing"


def test_backtest_cannot_redirect_output(tmp_path, monkeypatch):
    original = demo.backtest.run_qlib_backtest

    def redirect(*args, **kwargs):
        summary = original(*args, **kwargs)
        summary.universe = "../../outside"
        return summary

    monkeypatch.setattr(demo.backtest, "run_qlib_backtest", redirect)
    with pytest.raises(ValueError, match="universe"):
        demo.build_demo(tmp_path)
    assert not (tmp_path / "demo").exists()
    assert not (tmp_path / "outside_equal_weight.json").exists()


@pytest.mark.parametrize("passed", [True, False])
def test_unexpected_gate_outcomes_do_not_create_a_run(tmp_path, monkeypatch, passed):
    original = demo.factors.FactorEvaluator.evaluate

    def evaluate(*args, **kwargs):
        report = original(*args, **kwargs)
        report.gate.passed = passed
        return report

    monkeypatch.setattr(demo.factors.FactorEvaluator, "evaluate", evaluate)
    with pytest.raises(ValueError, match="spread.*scaled"):
        demo.build_demo(tmp_path)
    assert not (tmp_path / "demo").exists()


@pytest.mark.parametrize(
    "damage",
    [
        lambda rows: rows[:1],
        lambda rows: rows[-1:],
        lambda rows: rows[1:],
        lambda rows: rows[:2] + rows[3:],
        lambda rows: rows[:3] + rows[4:],
        lambda rows: rows[:2] + [rows[2], *rows[2:]],
        lambda rows: [*rows[:-1], {**rows[-1], "event_id": "wrong"}],
    ],
    ids=["no-finish", "finish-only", "no-start", "no-gate", "no-node", "duplicate", "cursor"],
)
def test_detect_broken_replay(tmp_path, damage):
    path = copytree(FIXTURE, tmp_path / "demo")
    events = path / "events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    events.write_text("".join(json.dumps(row) + "\n" for row in damage(rows)))
    with pytest.raises(ValueError, match="Incomplete event stream"):
        DemoRun.load(path)


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (0, {"status": "paused"}),
        (2, {"gate": {"passed": True, "reasons": []}}),
        (3, {"evaluated": 0}),
        (5, {"status": "REFINED"}),
        (-1, {"budget": 3}),
        (-1, {"evaluated": 1}),
        (-1, {"status": "running"}),
    ],
)
def test_replay_requires_consistent_payloads(tmp_path, index, change):
    path = copytree(FIXTURE, tmp_path / "demo")
    events = path / "events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    rows[index]["payload"].update(change)
    events.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Incomplete event stream"):
        DemoRun.load(path)


def test_invalid_wire_contracts():
    run = DemoRun.load(FIXTURE)
    event = run.events[1].model_dump()
    for change in (
        {"event_type": "unknown"},
        {"event_type": "gate_evaluated"},
        {"node_id": None},
        {"event_id": "bad\nid"},
    ):
        with pytest.raises(ValidationError):
            EventRecord.model_validate({**event, **change})
    for change in ({"evaluated": 3}, {"resume_from_node_id": "scaled"}):
        with pytest.raises(ValidationError):
            RunManifest.model_validate({**run.manifest.model_dump(), **change})
    summary = run.backtests[0].model_dump()
    point = summary["daily"][0]
    for daily in ([point, point], [{**point, "split": "test"}], [{**point, "nav": float("inf")}]):
        with pytest.raises(ValidationError):
            BacktestSummary.model_validate({**summary, "daily": daily})
