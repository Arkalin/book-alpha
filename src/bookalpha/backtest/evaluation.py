"""Evaluate an immutable evolution result on its primary and transfer universes."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import norm

from bookalpha.config import ExperimentConfig, load_experiment_config
from bookalpha.data.loader import (
    frozen_test_access,
    load_alpha158,
    load_forward_returns,
    load_market_data,
)
from bookalpha.sandbox.runner import execute_factor_in_sandbox
from bookalpha.schemas import (
    BacktestSummary,
    EvolutionNode,
    NodeStatus,
    RobustnessMetrics,
    RunManifest,
    SplitMode,
    SynthesisMode,
)
from bookalpha.schemas.backtest import FactorRankIC, TestFactorRanks

from .metrics import daily_rank_ic
from .runner import run_qlib_backtest
from .stats import compute_bh_fdr, compute_deflated_sharpe_ratio
from .synthesis import ICIR_PROTOCOL, fit_synthesis

_MATRIX_RECEIPT = ".m6-frozen-evaluation"
_RUN_RECEIPT = "test_evaluation.sqlite3"


class _MatrixReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    universes: tuple[str, ...]
    digests: dict[
        Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")],
        Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")],
    ] = Field(min_length=1)


@dataclass(frozen=True)
class _FrozenEvaluation:
    manifest: RunManifest
    config: ExperimentConfig
    nodes: list[EvolutionNode]
    digest: str
    legacy_digest: str


def _factor(node: EvolutionNode, frame: pd.DataFrame, cfg: ExperimentConfig) -> pd.Series:
    if not node.code or node.diagnosis is None:
        raise ValueError(f"Missing evaluated code or diagnosis for {node.node_id}")
    signal, report = execute_factor_in_sandbox(node.code, frame, config=cfg.evolution)
    if not report.passed or signal is None or not signal.index.equals(frame.index):
        raise ValueError(f"Frozen factor {node.node_id} failed sandbox or alignment checks")
    return signal * node.diagnosis.signal_sign


def _rank_ic_pvalue(factor: pd.Series, labels: pd.Series, horizon: int) -> float:
    """Two-sided test of mean daily RankIC, with Bartlett HAC for overlapping labels."""
    ranks = pd.concat([factor.rename("x"), labels.rename("y")], axis=1).dropna()
    ranks = ranks.groupby(level="datetime").rank()
    centered = ranks - ranks.groupby(level="datetime").transform("mean")
    sums = (centered.x * centered.y).groupby(level="datetime").sum()
    squares = centered.pow(2).groupby(level="datetime").sum()
    # Keep holes in the session grid when computing lagged covariances.
    series = (sums / np.sqrt(squares.x * squares.y)).reindex(
        labels.index.get_level_values("datetime").unique().sort_values()
    )
    n = int(series.count())
    if n <= horizon:
        return 1.0
    deviations = series - series.mean()
    variance = float(deviations.pow(2).sum())
    for lag in range(1, horizon):
        variance += 2 * (1 - lag / horizon) * float((deviations * deviations.shift(lag)).sum())
    if variance <= 0:
        # No estimated sampling variation. Treat this as an untestable candidate for FDR.
        return 1.0
    return float(2 * norm.sf(abs(series.mean()) * n / np.sqrt(variance)))


def _robustness(
    summary: BacktestSummary,
    nodes: Sequence[EvolutionNode],
    evaluated: int,
    significant: float | None,
) -> RobustnessMetrics:
    counts = Counter(node.status for node in nodes)
    wealth = pd.Series([p.nav for p in summary.daily if p.split == SplitMode.TEST])
    returns = wealth.div(wealth.shift(fill_value=1.0)) - 1
    trials = 1 if summary.synthesis_mode == SynthesisMode.ALPHA158_BASELINE else evaluated
    dsr = None
    if trials and len(returns) >= 4 and returns.std() > 0:
        standardized = (returns - returns.mean()) / returns.std(ddof=0)
        dsr = compute_deflated_sharpe_ratio(
            float(returns.mean() / returns.std()),
            num_trials=trials,
            n_obs=len(returns),
            skewness=float(standardized.pow(3).mean()),
            kurtosis=max(1.0, float(standardized.pow(4).mean())),
        )
    return RobustnessMetrics(
        total_evaluated=evaluated,
        accepted_count=counts[NodeStatus.ACCEPTED],
        acceptance_rate=counts[NodeStatus.ACCEPTED] / evaluated if evaluated else 0,
        rejected_count=counts[NodeStatus.REJECTED],
        reverted_count=counts[NodeStatus.REVERTED],
        abandoned_count=counts[NodeStatus.ABANDONED],
        deflated_sharpe_ratio=dsr,
        bh_fdr_significant_ratio=significant,
        subperiod_metrics=summary.metadata.get("subperiod_metrics", {}),
    )


def _load_frozen(run: Path) -> tuple[RunManifest, ExperimentConfig, list[EvolutionNode]]:
    manifest = RunManifest.model_validate_json((run / "manifest.json").read_bytes())
    if (
        manifest.exp_id != run.name
        or manifest.is_mock
        or manifest.status != "completed"
        or manifest.ablation_name == "live_demo"
    ):
        raise ValueError(f"{run}: final evaluation requires a completed real experiment")
    cfg = load_experiment_config(run / "config_snapshot.yaml")
    if not cfg.config_frozen:
        raise ValueError("Test is sealed until the experiment snapshot sets config_frozen=true")
    nodes = [
        EvolutionNode.model_validate_json(line)
        for line in (run / "evolution_tree.jsonl").read_bytes().splitlines()
        if line.strip()
    ]
    if len({node.node_id for node in nodes}) != len(nodes):
        raise ValueError("Duplicate node ID in evolution tree")
    if sum(n.diagnosis is not None for n in nodes) != manifest.evaluated:
        raise ValueError("Diagnosed candidate count disagrees with manifest.evaluated")
    for n in nodes:
        if n.status == NodeStatus.ACCEPTED and (
            n.diagnosis is None or not n.diagnosis.gate.passed or not n.code
        ):
            raise ValueError(f"Accepted factor {n.node_id} has no passing diagnosis or code")
        if n.diagnosis is not None and not n.code:
            raise ValueError(f"Diagnosed factor {n.node_id} has no code")
    return manifest, cfg, nodes


def _test_inputs(
    universe: str, history: pd.DataFrame, pool: Sequence[EvolutionNode], cfg: ExperimentConfig
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    market = load_market_data(cfg.base, universe=universe, mode=SplitMode.TEST)
    # A rolling factor must see its pre-Test observations at the boundary.
    if not pool:
        return market, {}
    context = pd.concat([history, market])
    return market, {n.node_id: _factor(n, context, cfg).loc[market.index] for n in pool}


def _test_rank_ic(
    factors: Mapping[str, pd.Series], labels: pd.Series, horizon: int
) -> TestFactorRanks:
    ranks = {}
    for node_id, signed_factor in factors.items():
        daily = daily_rank_ic(signed_factor, labels)
        ranks[node_id] = FactorRankIC(
            rank_ic=float(daily.mean()) if not daily.empty else None, trading_days=len(daily)
        )
    return TestFactorRanks(primary_horizon=horizon, factors=ranks)


def _backtests(
    manifest: RunManifest,
    cfg: ExperimentConfig,
    nodes: list[EvolutionNode],
    universes: Sequence[str],
) -> Iterator[BacktestSummary]:
    primary = cfg.base.universe.primary
    source = load_market_data(cfg.base, universe=primary)
    h = cfg.base.labels.primary_horizon
    labels = load_forward_returns(cfg.base, universe=primary, horizons=[h], market=source)[h]
    valid = labels.loc[str(cfg.base.splits.valid.start_date) : str(cfg.base.splits.valid.end_date)]
    pool = [n for n in nodes if n.status == NodeStatus.ACCEPTED]
    factors = {}
    pvalues = []
    for node in nodes:
        if node.diagnosis is None:
            continue
        signal = _factor(node, source, cfg)
        pvalues.append(_rank_ic_pvalue(signal.reindex(valid.index), valid, h))
        if node.status == NodeStatus.ACCEPTED:
            factors[node.node_id] = signal
    significant = (
        sum(compute_bh_fdr(pvalues, alpha=cfg.backtest.stats.fdr_alpha)) / len(pvalues)
        if pvalues
        else None
    )
    alpha = load_alpha158(cfg.base, universe=primary)
    modes = list(SynthesisMode) if pool else [SynthesisMode.ALPHA158_BASELINE]
    models = {}
    for mode in modes:
        models[mode] = fit_synthesis(
            {} if mode == SynthesisMode.ALPHA158_BASELINE else factors,
            labels,
            mode=mode,
            config=cfg.backtest,
            splits=cfg.base.splits,
            market=source,
            alpha158=alpha,
            random_seed=cfg.base.random_seed,
        )

    # Weights come from the primary pool even when only transfer results are requested.
    primary_test = None
    primary_test_labels = None
    test_models = models.copy()
    if pool:
        with frozen_test_access():
            primary_test = _test_inputs(primary, source, pool, cfg)
            primary_market, primary_factors = primary_test
            primary_test_labels = load_forward_returns(
                cfg.base, universe=primary, mode=SplitMode.TEST, horizons=[h], market=primary_market
            )[h]
            test_models[SynthesisMode.ROLLING_ICIR] = models[
                SynthesisMode.ROLLING_ICIR
            ].with_test_weights(primary_factors, primary_test_labels, market=primary_market)

    for universe in universes:
        history = source if universe == primary else load_market_data(cfg.base, universe=universe)
        hist_factors = (
            factors if universe == primary else {n.node_id: _factor(n, history, cfg) for n in pool}
        )
        hist_alpha = alpha if universe == primary else load_alpha158(cfg.base, universe=universe)
        historical = {}
        for mode, model in models.items():
            signal = model.predict(
                {} if mode == SynthesisMode.ALPHA158_BASELINE else hist_factors,
                market=history,
                alpha158=hist_alpha,
            )
            historical[mode] = run_qlib_backtest(
                signal, exp_id=manifest.exp_id, config=cfg, universe=universe, synthesis_mode=mode
            )
        with frozen_test_access():
            test, held_factors = (
                primary_test
                if universe == primary and primary_test is not None
                else _test_inputs(universe, history, pool, cfg)
            )
            test_factor_ranks = TestFactorRanks(primary_horizon=h, factors={})
            if held_factors:
                # Reporting must not use primary-pool outcomes for the transfer pool.
                test_labels = primary_test_labels if universe == primary else None
                if test_labels is None:
                    test_labels = load_forward_returns(
                        cfg.base, universe=universe, mode=SplitMode.TEST, horizons=[h], market=test
                    )[h]
                test_factor_ranks = _test_rank_ic(held_factors, test_labels, h)
            held_alpha = load_alpha158(cfg.base, universe=universe, mode=SplitMode.TEST)
            for mode, model in test_models.items():
                signal = model.predict(
                    {} if mode == SynthesisMode.ALPHA158_BASELINE else held_factors,
                    market=test,
                    alpha158=held_alpha,
                )
                held = run_qlib_backtest(
                    signal,
                    exp_id=manifest.exp_id,
                    config=cfg,
                    universe=universe,
                    synthesis_mode=mode,
                    split_mode=SplitMode.TEST,
                )
                full = historical[mode]
                full.test = held.test
                full.daily.extend(held.daily)
                full.metadata.update(
                    fit_universe=primary,
                    test_factor_rank_ic=test_factor_ranks.model_dump(mode="json"),
                    bh_fdr_sample="primary Valid, all diagnosed candidates",
                    dsr_sample="Test daily net returns; Gaussian-null trial Sharpe variance",
                    dsr_trials=1 if mode == SynthesisMode.ALPHA158_BASELINE else manifest.evaluated,
                    subperiod_metrics={
                        **full.metadata.get("subperiod_metrics", {}),
                        **held.metadata.get("subperiod_metrics", {}),
                    },
                    held_past_quote_coverage={
                        **full.metadata.get("held_past_quote_coverage", {}),
                        **held.metadata.get("held_past_quote_coverage", {}),
                    },
                )
                full.robustness = _robustness(full, nodes, manifest.evaluated, significant)
                yield BacktestSummary.model_validate(full.model_dump())


def _publish(directory: Path, results: Mapping[str, str]) -> None:
    directory.mkdir(exist_ok=True)
    for name, payload in results.items():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
            tmp = Path(temp.name)
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(directory / name)
        finally:
            tmp.unlink(missing_ok=True)


def _prepare_frozen_evaluation(run: Path, universes: Sequence[str]) -> _FrozenEvaluation:
    manifest, cfg, nodes = _load_frozen(run)
    if (
        not universes
        or len(set(universes)) != len(universes)
        or not set(universes).issubset(
            [cfg.base.universe.primary, *cfg.base.universe.generalization]
        )
    ):
        raise ValueError(f"Duplicate or unconfigured evaluation universe: {universes}")
    key = hashlib.sha256(
        json.dumps(
            [
                manifest.model_dump(mode="json"),
                cfg.model_dump(mode="json"),
                [n.model_dump(mode="json") for n in nodes],
                sorted(universes),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    legacy_key = key
    if any(n.status == NodeStatus.ACCEPTED for n in nodes):
        key = hashlib.sha256(f"{key}:{ICIR_PROTOCOL}".encode()).hexdigest()
    return _FrozenEvaluation(manifest, cfg, nodes, key, legacy_key)


def _reject_untracked_results(run: Path) -> None:
    for path in (run / "backtest").glob("*.json"):
        previous = BacktestSummary.model_validate_json(path.read_bytes())
        if previous.test is not None:
            raise ValueError(f"{path} already contains Test results without a matching receipt")


def _read_matrix_receipt(path: Path) -> _MatrixReceipt | None:
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return _MatrixReceipt.model_validate_json(payload)
    except ValueError as exc:
        raise ValueError(
            f"{path}: invalid or legacy frozen matrix receipt; reconcile manually"
        ) from exc


def _preflight_run_receipt(run: Path, digest: str, *, resuming: bool) -> None:
    path = run / _RUN_RECEIPT
    if path.exists():
        if not resuming:
            raise ValueError(f"{path}: Test was already requested outside this matrix")
        # Read without creating or updating a receipt during the matrix preflight.
        try:
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
                tables = {
                    row[0]
                    for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                row = (
                    db.execute("SELECT digest FROM freeze WHERE id=1").fetchone()
                    if "freeze" in tables
                    else None
                )
                reports = (
                    "reports" in tables and db.execute("SELECT 1 FROM reports LIMIT 1").fetchone()
                )
        except sqlite3.Error as exc:
            raise ValueError(f"{path}: cannot verify frozen Test receipt: {exc}") from exc
        if (row is not None and row[0] != digest) or (reports and row is None):
            raise ValueError(f"{path}: Test receipt does not match the frozen matrix")
        if reports:
            return
    _reject_untracked_results(run)


def _matrix_digests(
    root: Path,
    groups: Sequence[str],
    universes: Sequence[str],
    previous: _MatrixReceipt | None,
    *,
    current: _FrozenEvaluation | None = None,
) -> dict[str, str]:
    if previous is not None and (
        previous.universes != tuple(sorted(universes)) or previous.digests.keys() != set(groups)
    ):
        raise ValueError(f"{root}: groups or universes differ from the frozen matrix")
    digests = {}
    for group in groups:
        path = root / group
        prepared = (
            current
            if current is not None and current.manifest.exp_id == group
            else _prepare_frozen_evaluation(path, universes)
        )
        if previous is not None and previous.digests[group] != prepared.digest:
            raise ValueError(f"{path}: evaluation inputs changed since the matrix was frozen")
        _preflight_run_receipt(path, prepared.digest, resuming=previous is not None)
        digests[group] = prepared.digest
    return digests


def seal_frozen_matrix(root: Path, groups: Sequence[str], universes: Sequence[str]) -> None:
    """Pin all runs before opening Test; only an identical matrix can resume the handoff."""
    receipt_path = root / _MATRIX_RECEIPT
    previous = _read_matrix_receipt(receipt_path)
    digests = _matrix_digests(root, groups, universes, previous)
    if previous is not None:
        return
    receipt = _MatrixReceipt(version=1, universes=tuple(sorted(universes)), digests=digests)
    # Link the fully written receipt so interruption cannot leave a partially written lock.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        ready = Path(temp) / _MATRIX_RECEIPT
        with ready.open("w", encoding="utf-8") as stream:
            stream.write(receipt.model_dump_json(indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(ready, receipt_path)
        except FileExistsError as exc:
            raise ValueError(f"{receipt_path}: another process froze this matrix; retry") from exc


def evaluate_run(run: Path, universes: Sequence[str]) -> int:
    """Lock the input specification before Test access. Replay completed results from disk."""
    prepared = _prepare_frozen_evaluation(run, universes)
    key, legacy_key = prepared.digest, prepared.legacy_digest
    receipt = _read_matrix_receipt(run.parent / _MATRIX_RECEIPT)
    if receipt is not None:
        if run.name not in receipt.digests:
            raise ValueError(f"{run}: not part of the frozen matrix")
        # M6 and M1 are separate processes. Recheck the entire seal after handoff.
        _matrix_digests(run.parent, list(receipt.digests), universes, receipt, current=prepared)
    with closing(sqlite3.connect(run / _RUN_RECEIPT, timeout=1)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS freeze (id INTEGER PRIMARY KEY, digest TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS reports (name TEXT PRIMARY KEY, payload TEXT)")
        with db:
            db.execute("INSERT OR IGNORE INTO freeze VALUES(1, ?)", (key,))
            digest = db.execute("SELECT digest FROM freeze WHERE id=1").fetchone()[0]
            if digest not in (key, legacy_key):
                raise ValueError("This evaluation already froze a different configuration or pool")
        # Roll back partial runs on failure. A concurrent invocation cannot open the holdout.
        db.execute("BEGIN IMMEDIATE")
        with db:
            results = dict(db.execute("SELECT name, payload FROM reports"))
            if digest != key:
                # Keep the old receipt and numbers. Replaying it may never reopen Test.
                if not results:
                    raise ValueError(
                        "Incomplete receipt for fixed Test weights cannot use rolling ICIR"
                    )
                for name, payload in results.items():
                    summary = BacktestSummary.model_validate_json(payload)
                    if summary.synthesis_mode == SynthesisMode.ROLLING_ICIR:
                        summary.metadata["icir_weight_protocol"] = "fixed_valid_end_weights"
                        results[name] = summary.model_dump_json(indent=2)
            elif not results:
                # Preserve completed Test reports imported from another machine or workflow.
                _reject_untracked_results(run)
                for summary in _backtests(
                    prepared.manifest, prepared.config, prepared.nodes, universes
                ):
                    name = f"{summary.universe}_{summary.synthesis_mode.value}.json"
                    results[name] = summary.model_dump_json(indent=2)
                db.executemany("INSERT INTO reports VALUES(?, ?)", results.items())
        _publish(run / "backtest", results)
        return len(results)
