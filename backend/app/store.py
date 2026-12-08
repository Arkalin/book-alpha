"""Read-only repository for persisted BookAlpha experiment artifacts."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from bookalpha.config import ExperimentConfig, load_experiment_config
from bookalpha.rag.index import RUN_INDEX_VERSION_FILE, load_run_index_version
from bookalpha.schemas import (
    BacktestSummary,
    ChapterCoverage,
    EventRecord,
    EvolutionNode,
    ExperienceEntry,
    NodeStatus,
    RejectReasonCategory,
    RunManifest,
    RunPayload,
    UsageSummary,
)

from .schemas import (
    BacktestHighlight,
    EvolutionTreeResponse,
    ExperimentOverviewResponse,
    NoveltyOverview,
    TreeEdge,
)

logger = logging.getLogger(__name__)

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ModelT = TypeVar("_ModelT", bound=BaseModel)


class InvalidIdentifierError(ValueError):
    """Raised when an experiment or node identifier is unsafe."""


class ExperimentNotFoundError(LookupError):
    """Raised when the requested experiment directory or manifest does not exist."""


class NodeNotFoundError(LookupError):
    """Raised when a node is not present in an experiment's evolution tree."""


class ArtifactCorruptError(ValueError):
    """Raised when a persisted experiment file fails schema validation."""


def _read_json_model(path: Path, model: type[_ModelT]) -> _ModelT:
    try:
        return model.model_validate_json(path.read_bytes())
    except (ValidationError, ValueError, OSError) as exc:
        raise ArtifactCorruptError(f"Failed to parse {path.name}: {exc}") from exc


def _read_jsonl_models(path: Path, model: type[_ModelT]) -> list[_ModelT]:
    if not path.is_file():
        return []
    records: list[_ModelT] = []
    try:
        raw_lines = path.read_bytes().splitlines()
    except OSError as exc:
        raise ArtifactCorruptError(f"Failed to read {path.name}: {exc}") from exc

    for line_no, raw_line in enumerate(raw_lines, start=1):
        if not raw_line.strip():
            continue
        try:
            records.append(model.model_validate_json(raw_line))
        except (ValidationError, ValueError) as exc:
            raise ArtifactCorruptError(
                f"Failed to parse {path.name} line {line_no}: {exc}"
            ) from exc
    return records


class RunStore:
    """Safe, schema-validated reader for `runs/<exp_id>/` directories."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir.expanduser().resolve()

    def _resolve_experiment_dir(self, exp_id: str) -> Path:
        if not _SAFE_ID_PATTERN.fullmatch(exp_id):
            raise InvalidIdentifierError(f"Invalid experiment id: {exp_id!r}")
        candidate = (self.runs_dir / exp_id).resolve()
        if candidate.parent != self.runs_dir:
            raise InvalidIdentifierError(f"Invalid experiment path: {exp_id!r}")
        if not candidate.is_dir() or not (candidate / "manifest.json").is_file():
            raise ExperimentNotFoundError(f"Experiment {exp_id!r} not found")
        return candidate

    def list_experiments(self) -> list[RunManifest]:
        if not self.runs_dir.is_dir():
            return []
        manifests: list[RunManifest] = []
        for entry in sorted(self.runs_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            manifest_path = entry / "manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                manifests.append(_read_json_model(manifest_path, RunManifest))
            except ArtifactCorruptError as exc:
                logger.warning("Skipping invalid manifest in %s: %s", entry.name, exc)
        return manifests

    def get_manifest(self, exp_id: str) -> RunManifest:
        exp_dir = self._resolve_experiment_dir(exp_id)
        return _read_json_model(exp_dir / "manifest.json", RunManifest)

    def get_config_snapshot(self, exp_id: str) -> ExperimentConfig:
        path = self._resolve_experiment_dir(exp_id) / "config_snapshot.yaml"
        try:
            return load_experiment_config(path)
        except FileNotFoundError:
            raise
        except (ValueError, OSError, yaml.YAMLError) as exc:
            raise ArtifactCorruptError(f"Failed to parse {path.name}: {exc}") from exc

    def get_rag_index_version(self, exp_id: str) -> str | None:
        directory = self._resolve_experiment_dir(exp_id)
        try:
            return load_run_index_version(directory)
        except (ValueError, OSError) as exc:
            raise ArtifactCorruptError(f"Failed to read {RUN_INDEX_VERSION_FILE}: {exc}") from exc

    def get_nodes(self, exp_id: str) -> list[EvolutionNode]:
        exp_dir = self._resolve_experiment_dir(exp_id)
        return _read_jsonl_models(exp_dir / "evolution_tree.jsonl", EvolutionNode)

    def get_tree(self, exp_id: str) -> EvolutionTreeResponse:
        nodes = self.get_nodes(exp_id)
        edges = [
            TreeEdge(source=node.parent_id, target=node.node_id)
            for node in nodes
            if node.parent_id is not None
        ]
        return EvolutionTreeResponse(nodes=nodes, edges=edges)

    def get_node(self, exp_id: str, node_id: str) -> EvolutionNode:
        nodes = self.get_nodes(exp_id)
        for node in nodes:
            if node.node_id == node_id:
                return node
        raise NodeNotFoundError(f"Node {node_id!r} not found in experiment {exp_id!r}")

    def get_backtests(self, exp_id: str) -> list[BacktestSummary]:
        exp_dir = self._resolve_experiment_dir(exp_id)
        backtest_dir = exp_dir / "backtest"
        if not backtest_dir.is_dir():
            return []
        return [
            _read_json_model(path, BacktestSummary) for path in sorted(backtest_dir.glob("*.json"))
        ]

    def get_coverage(self, exp_id: str) -> ChapterCoverage:
        exp_dir = self._resolve_experiment_dir(exp_id)
        coverage_path = exp_dir / "chapter_coverage.json"
        if not coverage_path.is_file():
            return ChapterCoverage(exp_id=exp_id, entries=[])
        return _read_json_model(coverage_path, ChapterCoverage)

    def get_usage(self, exp_id: str) -> UsageSummary:
        exp_dir = self._resolve_experiment_dir(exp_id)
        usage_path = exp_dir / "usage.json"
        if not usage_path.is_file():
            return UsageSummary(exp_id=exp_id)
        return _read_json_model(usage_path, UsageSummary)

    def get_memory(self, exp_id: str) -> list[ExperienceEntry]:
        exp_dir = self._resolve_experiment_dir(exp_id)
        return _read_jsonl_models(exp_dir / "experience_memory.jsonl", ExperienceEntry)

    def get_events(self, exp_id: str) -> list[EventRecord]:
        exp_dir = self._resolve_experiment_dir(exp_id)
        return _read_jsonl_models(exp_dir / "events.jsonl", EventRecord)

    def get_overview(self, exp_id: str) -> ExperimentOverviewResponse:
        manifest = self.get_manifest(exp_id)
        nodes = self.get_nodes(exp_id)
        usage = self.get_usage(exp_id)
        backtests = self.get_backtests(exp_id)
        coverage = self.get_coverage(exp_id)
        events = self.get_events(exp_id)

        status_counts: Counter[str] = Counter()
        derivation_counts: Counter[str] = Counter()
        derivation_accepted: Counter[str] = Counter()
        reject_counts: Counter[str] = Counter()
        symptom_counts: Counter[str] = Counter()

        alpha158_corrs: list[float] = []
        ast_dists: list[int] = []

        for node in nodes:
            status_counts[node.status.value] += 1
            derivation_counts[node.derivation_type.value] += 1
            if node.status == NodeStatus.ACCEPTED:
                derivation_accepted[node.derivation_type.value] += 1
            if node.reject_reason_category != RejectReasonCategory.NONE:
                reject_counts[node.reject_reason_category.value] += 1

            novelty = node.novelty_metrics or (
                node.diagnosis.novelty if node.diagnosis is not None else None
            )
            if novelty is not None:
                if novelty.max_corr_alpha158 is not None:
                    alpha158_corrs.append(novelty.max_corr_alpha158)
                if novelty.ast_dist_to_source is not None:
                    ast_dists.append(novelty.ast_dist_to_source)

            if node.diagnosis is not None:
                for symptom in node.diagnosis.decay_symptoms:
                    symptom_counts[symptom.value] += 1

        accepted_count = status_counts.get(NodeStatus.ACCEPTED.value, 0)
        denominator = manifest.evaluated if manifest.evaluated > 0 else len(nodes)
        acceptance_rate = min(1.0, accepted_count / denominator) if denominator > 0 else 0.0

        novelty_overview = NoveltyOverview(
            count_with_alpha158_corr=len(alpha158_corrs),
            mean_max_corr_alpha158=mean(alpha158_corrs) if alpha158_corrs else None,
            median_max_corr_alpha158=median(alpha158_corrs) if alpha158_corrs else None,
            max_corr_alpha158_values=alpha158_corrs,
            ast_dist_to_source_values=ast_dists,
        )

        highlights = [
            BacktestHighlight(
                universe=bt.universe,
                synthesis_mode=bt.synthesis_mode,
                train_rank_ic=bt.train.rank_ic,
                valid_rank_ic=bt.valid.rank_ic,
                test_rank_ic=bt.test.rank_ic if bt.test is not None else None,
                valid_sharpe=bt.valid.sharpe,
                test_sharpe=bt.test.sharpe if bt.test is not None else None,
                valid_annual_return=bt.valid.annual_return,
                test_annual_return=bt.test.annual_return if bt.test is not None else None,
                valid_excess_annual_return=bt.valid.excess_annual_return,
                test_excess_annual_return=(
                    bt.test.excess_annual_return if bt.test is not None else None
                ),
                valid_max_drawdown=bt.valid.max_drawdown,
                test_max_drawdown=bt.test.max_drawdown if bt.test is not None else None,
                valid_daily_turnover=bt.valid.daily_turnover,
                test_daily_turnover=bt.test.daily_turnover if bt.test is not None else None,
                has_test=bt.test is not None,
            )
            for bt in backtests
        ]

        return ExperimentOverviewResponse(
            manifest=manifest,
            usage=usage,
            total_nodes=len(nodes),
            accepted_count=accepted_count,
            acceptance_rate=acceptance_rate,
            status_counts=dict(status_counts),
            derivation_type_counts=dict(derivation_counts),
            derivation_accepted_counts=dict(derivation_accepted),
            reject_reason_counts=dict(reject_counts),
            symptom_counts=dict(symptom_counts),
            novelty=novelty_overview,
            backtest_highlights=highlights,
            chapter_count=len(coverage.entries),
            event_count=len(events),
            has_events=bool(events),
        )

    def find_replayable_exp_id(
        self,
        preferred: str | None = None,
        *,
        allow_alternative: bool = False,
        exclude: str | None = None,
    ) -> str | None:
        def replayable(exp_id: str) -> bool:
            if exp_id == exclude or self.get_manifest(exp_id).status != "completed":
                return False
            events = self.get_events(exp_id)
            if not events:
                return False
            final = events[-1]
            return (
                final.exp_id == exp_id
                and final.stage == "finish"
                and isinstance(final.payload, RunPayload)
                and final.payload.status == "completed"
            )

        if preferred is not None:
            try:
                if replayable(preferred):
                    return preferred
            except (ArtifactCorruptError, ExperimentNotFoundError):
                if not allow_alternative:
                    raise
            if not allow_alternative:
                return None

        # Prefer complete real runs, then complete mock examples.
        ordered = sorted(self.list_experiments(), key=lambda m: (m.is_mock, m.exp_id))
        for manifest in ordered:
            if manifest.exp_id == preferred:
                continue
            try:
                if replayable(manifest.exp_id):
                    return manifest.exp_id
            except (ArtifactCorruptError, ExperimentNotFoundError, InvalidIdentifierError):
                continue
        return None
