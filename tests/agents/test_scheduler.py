"""Contract tests for the evolution scheduler, services, and run context."""

import subprocess
import sys
from datetime import UTC
from pathlib import Path
from unittest.mock import create_autospec

import pytest
from pandas import DataFrame

from bookalpha.agents.memory import load_events
from bookalpha.agents.services import EvolutionServices, default_evolution_services
from bookalpha.agents.state import (
    EXPLORATION_MODES,
    RuntimeContext,
    format_node_id,
    format_seed_id,
    parse_event_seq,
    parse_seed_index,
    schedule_exploration_mode_for_seed,
    schedule_exploration_modes,
)
from bookalpha.config import ExplorationQuotasConfig, LLMConfig, load_experiment_config
from bookalpha.rag import tools as rag_tools
from bookalpha.schemas import (
    ChapterCoverage,
    EventRecord,
    GatePayload,
    GateSummary,
    NodePayload,
    NodeStatus,
    RetrievalResult,
    RunPayload,
    UsageSummary,
)
from bookalpha.utils.llm import RoleLLMClient, UsageCallback

ROOT = Path(__file__).resolve().parents[2]
QUOTAS = ExplorationQuotasConfig(single_source=0.45, cross_synthesis=0.30, first_principles=0.25)


@pytest.mark.parametrize("random_seed", [0, 42, 52])
def test_exploration_schedule_is_reproducible_and_prefix_consistent(random_seed: int) -> None:
    schedule = schedule_exploration_modes(50, QUOTAS, random_seed=random_seed)
    assert len(schedule) == 50
    assert schedule_exploration_modes(50, QUOTAS, random_seed=random_seed) == schedule
    assert schedule_exploration_modes(9, QUOTAS, random_seed=random_seed) == schedule[:9]
    assert [
        schedule_exploration_mode_for_seed(index, QUOTAS, random_seed=random_seed)
        for index in range(1, 51)
    ] == schedule

    counts = dict.fromkeys(EXPLORATION_MODES, 0)
    for length, mode in enumerate(schedule, start=1):
        counts[mode] += 1
        for quota_mode in EXPLORATION_MODES:
            assert abs(counts[quota_mode] - length * getattr(QUOTAS, quota_mode)) < 1.0
        if length == 9:
            assert tuple(counts.values()) == (4, 3, 2)
        if length == 20:
            assert tuple(counts.values()) == (9, 6, 5)

    assert tuple(counts.values()) in {(22, 15, 13), (23, 15, 12)}


def test_exploration_schedule_normalizes_quotas_within_config_tolerance() -> None:
    quotas = ExplorationQuotasConfig(single_source=1.0, cross_synthesis=1e-6, first_principles=0.0)
    weights = {mode: getattr(quotas, mode) for mode in EXPLORATION_MODES}
    total = sum(weights.values())
    assert total != 1.0

    # A long schedule makes the drift from the unnormalized quotas observable.
    count = 2_100_000
    schedule = schedule_exploration_modes(count, quotas, random_seed=42)
    assert len(schedule) == count
    for mode in EXPLORATION_MODES:
        target = count * (weights[mode] / total)
        assert abs(schedule.count(mode) - target) < 1.0


def test_random_seed_breaks_tied_deficits() -> None:
    quotas = ExplorationQuotasConfig(single_source=0.5, cross_synthesis=0.5, first_principles=0.0)
    assert {
        schedule_exploration_mode_for_seed(1, quotas, random_seed=seed) for seed in range(8)
    } == {"single_source", "cross_synthesis"}


@pytest.mark.parametrize(("single_source", "cross_synthesis"), [(1.0, 0.0), (0.6, 0.4)])
def test_zero_quota_modes_are_never_scheduled(single_source: float, cross_synthesis: float) -> None:
    quotas = ExplorationQuotasConfig(
        single_source=single_source, cross_synthesis=cross_synthesis, first_principles=0.0
    )
    schedule = schedule_exploration_modes(50, quotas, random_seed=42)
    assert len(schedule) == 50
    assert schedule.count("single_source") == round(50 * single_source)
    assert schedule.count("cross_synthesis") == round(50 * cross_synthesis)
    assert "first_principles" not in schedule


def test_no_idea_rag_always_selects_first_principles() -> None:
    quotas = ExplorationQuotasConfig(single_source=1.0, cross_synthesis=0.0, first_principles=0.0)
    for index in range(1, 51):
        assert (
            schedule_exploration_mode_for_seed(index, quotas, random_seed=42, use_idea_rag=False)
            == "first_principles"
        )


def test_scheduler_validates_count_and_seed_index() -> None:
    assert schedule_exploration_modes(0, QUOTAS, random_seed=42) == []
    with pytest.raises(ValueError, match="count"):
        schedule_exploration_modes(-1, QUOTAS, random_seed=42)
    for index in (0, -1):
        for use_idea_rag in (True, False):
            with pytest.raises(ValueError, match="seed_index"):
                schedule_exploration_mode_for_seed(
                    index, QUOTAS, random_seed=42, use_idea_rag=use_idea_rag
                )


def test_seed_and_node_id_formatting() -> None:
    assert format_seed_id(1) == "seed-001"
    assert format_seed_id(1234) == "seed-1234"
    assert parse_seed_index(format_seed_id(1234)) == 1234
    assert parse_seed_index("seed-001") == parse_seed_index("seed-1") == 1
    assert format_node_id(seed_index=1, iteration=0) == "s001_i0_c0_r0"
    assert (
        format_node_id(seed_index=1234, iteration=2, critic_attempt=3, coder_attempt=4)
        == "s1234_i2_c3_r4"
    )
    assert parse_event_seq("event-123") == 123


@pytest.mark.parametrize("suffix", ["", "0", "000", "-1", "+1", "1 ", "1\n", "١", "1-extra"])
def test_id_parsers_reject_invalid_suffixes(suffix: str) -> None:
    assert parse_seed_index(f"seed-{suffix}") is None
    assert parse_event_seq(f"event-{suffix}") is None
    assert parse_seed_index("event-1") is None
    assert parse_event_seq("seed-1") is None


@pytest.mark.parametrize("seed_index", [0, -1])
def test_id_formatters_reject_invalid_seed_indices(seed_index: int) -> None:
    with pytest.raises(ValueError, match="seed_index"):
        format_seed_id(seed_index)
    with pytest.raises(ValueError, match="seed_index"):
        format_node_id(seed_index=seed_index, iteration=0)


@pytest.mark.parametrize("field", ["iteration", "critic_attempt", "coder_attempt"])
def test_node_id_rejects_negative_attempts_and_iterations(field: str) -> None:
    counters = dict(iteration=0, critic_attempt=0, coder_attempt=0)
    counters[field] = -1
    with pytest.raises(ValueError, match=field):
        format_node_id(seed_index=1, **counters)


def test_default_services_resolve_monkeypatched_rag_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    original = rag_tools.search_alpha_ideas
    first_result: list[RetrievalResult] = []
    first_search = create_autospec(original, return_value=first_result)
    monkeypatch.setattr(rag_tools, "search_alpha_ideas", first_search)
    services = default_evolution_services()
    assert services.search_alpha_ideas("reversal") is first_result

    second_result: list[RetrievalResult] = []
    second_search = create_autospec(original, return_value=second_result)
    monkeypatch.setattr(rag_tools, "search_alpha_ideas", second_search)
    assert services.search_alpha_ideas("momentum", view="raw_chunk", top_k=2) is second_result
    second_search.assert_called_once_with(
        "momentum",
        factor_family=None,
        exclude_chapters=None,
        view="raw_chunk",
        include_proxyable=True,
        top_k=2,
    )


def test_agent_services_and_state_import_without_heavy_dependencies() -> None:
    code = """
import sys
from typing import get_type_hints

from bookalpha.agents.services import default_evolution_services
from bookalpha.agents.state import SeedGraphState

default_evolution_services()
get_type_hints(SeedGraphState, include_extras=True)
blocked = {
    "bookalpha.testing", "pandas", "openai", "httpx", "tenacity", "langgraph", "langchain_core"
}
loaded = sorted(
    name for name in sys.modules
    if any(name == prefix or name.startswith(prefix + ".") for prefix in blocked)
)
assert not loaded, f"Unexpected imports: {loaded}"
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def runtime(tmp_path: Path) -> RuntimeContext:
    return RuntimeContext(
        exp_id="experiment",
        run_dir=tmp_path / "run",
        config=load_experiment_config(ROOT / "configs" / "ablations" / "full.yaml"),
        services=EvolutionServices(),
        df=DataFrame(),
        labels={},
        alpha158_factors={},
        evaluator=None,
    )


def test_runtime_persists_events_before_synchronous_callbacks(runtime: RuntimeContext) -> None:
    observed: list[EventRecord] = []

    def on_event(event: EventRecord) -> None:
        assert runtime.event_seq == parse_event_seq(event.event_id)
        expected = observed if event.stage == "preview" else [*observed, event]
        assert load_events(runtime.run_dir) == expected
        observed.append(event)

    runtime.on_event = on_event
    runtime.event_seq = 7
    seed_id, node_id = "seed-001", "s001_i0_c0_r0"
    started = runtime.emit_event(
        stage="start", payload=RunPayload(status="running", budget=9, evaluated=0)
    )
    node = runtime.emit_event(
        stage="hypothesis",
        payload=NodePayload(status=NodeStatus.PENDING, evaluated=0),
        seed_id=seed_id,
        node_id=node_id,
        role="researcher",
    )
    gate = runtime.emit_event(
        stage="diagnosing",
        payload=GatePayload(gate=GateSummary(passed=True, reasons=[])),
        seed_id=seed_id,
        node_id=node_id,
    )
    assert observed == [started, node, gate]
    assert [event.event_type for event in observed] == [
        "run_status",
        "node_status",
        "gate_evaluated",
    ]
    assert [event.event_id for event in observed] == ["event-8", "event-9", "event-10"]
    assert all(
        event.exp_id == runtime.exp_id and event.timestamp.tzinfo is UTC for event in observed
    )

    preview = runtime.emit_event(stage="preview", payload=started.payload, persist=False)
    assert preview.event_id == "event-11"
    assert observed == [started, node, gate, preview]
    assert load_events(runtime.run_dir) == [started, node, gate]


def test_runtime_preserves_event_sequence_when_append_fails(
    runtime: RuntimeContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_append(_run_dir: Path, _event: EventRecord) -> None:
        raise OSError("event write failed")

    observed: list[EventRecord] = []
    runtime.on_event = observed.append
    runtime.event_seq = 7
    payload = RunPayload(status="running", budget=9, evaluated=0)

    with monkeypatch.context() as patch:
        patch.setattr("bookalpha.agents.state.append_event", fail_append)
        with pytest.raises(OSError, match="event write failed"):
            runtime.emit_event(stage="start", payload=payload)

    assert runtime.event_seq == 7
    assert observed == []

    event = runtime.emit_event(stage="start", payload=payload)
    assert event.event_id == "event-8"
    assert runtime.event_seq == 8
    assert observed == load_events(runtime.run_dir) == [event]


def test_runtime_caches_role_clients_and_tracks_usage(runtime: RuntimeContext) -> None:
    assert runtime.coverage == ChapterCoverage(exp_id=runtime.exp_id)
    assert runtime.usage == UsageSummary(exp_id=runtime.exp_id)
    constructed: list[str] = []

    def factory(
        config: LLMConfig, *, role: str, on_usage: UsageCallback | None = None
    ) -> RoleLLMClient:
        assert config is runtime.config.llm
        constructed.append(role)
        return RoleLLMClient(
            role=role, role_config=config.roles.researcher, client=object(), on_usage=on_usage
        )

    runtime.services.llm_client_factory = factory
    researcher = runtime.get_llm_client("researcher")
    assert runtime.get_llm_client("researcher") is researcher
    assert runtime.get_llm_client("critic") is not researcher
    assert constructed == ["researcher", "critic"]
    assert researcher.on_usage is not None
    researcher.on_usage(
        role="researcher", model=researcher.model, input_tokens=3, output_tokens=5, retries=1
    )
    assert runtime.usage is not None
    assert runtime.usage.total_requests == 1
    assert runtime.usage.total_input_tokens == 3
    assert runtime.usage.total_output_tokens == 5
    assert runtime.usage.total_retries == 1
