"""Offline client for M5/M6. Read synthetic artifacts, never execute stored code."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from bookalpha.schemas import (
    BacktestSummary,
    ChapterCoverage,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    GatePayload,
    GateSummary,
    NodePayload,
    RunManifest,
    RunPayload,
    UsageSummary,
)

T = TypeVar("T", bound=BaseModel)


def _lines(path: Path, model: type[T]) -> list[T]:
    return [model.model_validate_json(line) for line in path.read_bytes().splitlines()]


@dataclass
class DemoRun:
    manifest: RunManifest
    nodes: list[EvolutionNode]
    events: list[EventRecord]
    memory: list[ExperienceEntry]
    coverage: ChapterCoverage
    usage: UsageSummary
    backtests: list[BacktestSummary]

    @classmethod
    def load(cls, path: Path) -> DemoRun:
        manifest = RunManifest.model_validate_json((path / "manifest.json").read_bytes())
        if not manifest.is_mock or manifest.status != "completed" or path.name != manifest.exp_id:
            raise ValueError("Expected a completed mock run in its own experiment directory")
        result = cls(
            manifest=manifest,
            nodes=_lines(path / "evolution_tree.jsonl", EvolutionNode),
            events=_lines(path / "events.jsonl", EventRecord),
            memory=_lines(path / "experience_memory.jsonl", ExperienceEntry),
            coverage=ChapterCoverage.model_validate_json(
                (path / "chapter_coverage.json").read_bytes()
            ),
            usage=UsageSummary.model_validate_json((path / "usage.json").read_bytes()),
            backtests=[
                BacktestSummary.model_validate_json(p.read_bytes())
                for p in sorted((path / "backtest").glob("*.json"))
            ],
        )
        exp_ids = {
            result.coverage.exp_id,
            result.usage.exp_id,
            *(r.exp_id for r in result.backtests),
            *(e.exp_id for e in result.events),
            *(m.exp_id for m in result.memory),
        }
        if exp_ids != {manifest.exp_id}:
            raise ValueError("Mixed experiment ids")
        if not result.backtests or any(b.test is not None for b in result.backtests):
            raise ValueError("Expected Train + Valid demo backtests")
        result._check_events()
        ids = {n.node_id for n in result.nodes}
        references = [n.parent_id for n in result.nodes]
        references.extend(m.node_id for m in result.memory)
        if len(ids) != len(result.nodes) or any(i is not None and i not in ids for i in references):
            raise ValueError("Invalid node references")
        return result

    def _check_events(self) -> None:
        """Check the ordered demo stream against independently persisted decisions."""
        events = iter(self.events)
        seen: set[str] = set()

        def expect(
            stage: str,
            payload: RunPayload | GatePayload | NodePayload,
            node: EvolutionNode | None = None,
        ) -> None:
            event = next(events, None)
            if (
                event is None
                or event.event_id in seen
                or event.stage != stage
                or event.payload != payload
                or event.node_id != (node.node_id if node else None)
                or event.seed_id != (node.seed_id if node else None)
            ):
                raise ValueError(f"Incomplete event stream: expected {stage} at #{len(seen) + 1}")
            seen.add(event.event_id)

        budget = self.manifest.budget
        evaluated = 0
        expect("start", RunPayload(status="running", budget=budget, evaluated=0))
        for node in self.nodes:
            if node.diagnosis is not None:
                gate = node.diagnosis.gate
                expect(
                    "diagnosing",
                    GatePayload(gate=GateSummary(passed=gate.passed, reasons=gate.reasons)),
                    node,
                )
                evaluated += 1
            expect("decision", NodePayload(status=node.status, evaluated=evaluated), node)
        if evaluated != self.manifest.evaluated:
            raise ValueError("Incomplete event stream: diagnosis count differs from manifest")
        expect("finish", RunPayload(status="completed", budget=budget, evaluated=evaluated))
        cursor = self.manifest.last_event_id
        if next(events, None) is not None or self.events[-1].event_id != cursor:
            raise ValueError("Incomplete event stream: invalid final cursor")

    def sse(self) -> Iterator[str]:
        for event in self.events:
            yield (
                f"id: {event.event_id}\nevent: {event.event_type}\n"
                f"data: {event.model_dump_json()}\n\n"
            )
