"""Bounded research factor execution, dynamic causality and output health.

Linux enforces address-space/CPU limits. macOS uses CPU limits and sampled RSS
supervision, which is not a hard memory boundary. Unsupported supervision fails
closed. This is not a hostile multi-tenant execution service.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bookalpha.config import EvolutionConfig, load_evolution_config
from bookalpha.schemas import DynamicCheckResult, HealthCheckResult, SandboxReport

from ._protocol import MAX_PAYLOAD, dumps, encode_frame, prepare_frame
from .ast_checker import _analyze


class _WorkerError(RuntimeError):
    def __init__(self, kind: str, message: str, trace: str | None = None) -> None:
        self.kind = kind
        self.trace = trace
        super().__init__(message)


def _rss(pid: int) -> int:
    if sys.platform.startswith("linux"):
        status = Path(f"/proc/{pid}/status").read_text()
        line = next((s for s in status.splitlines() if s.startswith("VmRSS:")), None)
        return 0 if line is None else int(line.split()[1]) * 1024
    if sys.platform == "darwin":
        result = subprocess.run(
            ["/bin/ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=1,
            check=False,
        )
        if not result.stdout.strip():
            raise ProcessLookupError(pid)
        return int(result.stdout.strip()) * 1024
    raise RuntimeError("UnsupportedPlatform: RSS supervision is unavailable")


def _run_worker(code: str, frame: pd.DataFrame, cfg: EvolutionConfig, deadline: float) -> pd.Series:
    if sys.platform not in {"linux", "darwin"}:
        raise _WorkerError("UnsupportedPlatform", "Generated execution requires Linux or macOS")
    if cfg.sandbox.memory_limit_mb <= 0 or cfg.sandbox.timeout_seconds <= 0:
        raise _WorkerError("ResourceLimit", "Memory and timeout budgets must be positive")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _WorkerError("Timeout", "Overall sandbox deadline exceeded")
    payload = dumps(
        {
            "code": code,
            "frame": encode_frame(frame),
            "memory_mb": cfg.sandbox.memory_limit_mb,
            "cpu_seconds": remaining,
        }
    )
    env = {
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
    }
    worker = [sys.executable, "-I", "-m", "bookalpha.sandbox._worker"]
    with tempfile.TemporaryDirectory(prefix="bookalpha-") as directory:
        # Files bound output buffering; the child cannot choose a pickle or parent object.
        with (
            tempfile.TemporaryFile() as incoming,
            tempfile.TemporaryFile() as outgoing,
            tempfile.TemporaryFile() as errors,
        ):
            incoming.write(payload)
            incoming.seek(0)
            process = subprocess.Popen(
                worker,
                stdin=incoming,
                stdout=outgoing,
                stderr=errors,
                cwd=directory,
                env=env,
                start_new_session=True,
            )
            try:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise _WorkerError("Timeout", "Overall sandbox deadline exceeded")
                    try:
                        rss = _rss(process.pid)
                    except (FileNotFoundError, ProcessLookupError):
                        if process.poll() is not None:
                            break
                        raise _WorkerError("ResourceLimit", "Cannot supervise worker RSS") from None
                    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                        raise _WorkerError(
                            "ResourceLimit", "Cannot supervise worker RSS: " + str(exc)
                        ) from exc
                    if rss > cfg.sandbox.memory_limit_mb * 1024 * 1024:
                        raise _WorkerError("MemoryLimit", "Worker RSS exceeded memory budget")
                    if outgoing.tell() > MAX_PAYLOAD or errors.tell() > MAX_PAYLOAD:
                        raise _WorkerError("Protocol", "Worker output budget exceeded")
                    time.sleep(min(0.02, max(0, deadline - time.monotonic())))
                if time.monotonic() >= deadline:
                    raise _WorkerError("Timeout", "Overall sandbox deadline exceeded")
                outgoing.seek(0)
                raw = outgoing.read(MAX_PAYLOAD + 1)
                if process.returncode != 0:
                    errors.seek(0)
                    raise _WorkerError(
                        "WorkerCrash",
                        f"Worker exited {process.returncode}",
                        errors.read(6000).decode(errors="replace"),
                    )
                if len(raw) > MAX_PAYLOAD:
                    raise _WorkerError("Protocol", "Worker output budget exceeded")
                try:
                    result = json.loads(raw)
                    if not result["ok"]:
                        raise _WorkerError(
                            result.get("error_type", "Execution"),
                            result["error"],
                            result.get("traceback"),
                        )
                    values = result["values"]
                    if len(values) != len(frame) or any(
                        type(v) not in (float, int, str, type(None)) for v in values
                    ):
                        raise ValueError("Invalid signal payload")
                    return pd.Series(
                        [np.nan if v is None else float(v) for v in values],
                        index=frame.index,
                        dtype=float,
                    )
                except (ValueError, KeyError, TypeError, OverflowError) as exc:
                    raise _WorkerError("Protocol", "Invalid worker response") from exc
            finally:
                # Reap the group even when the direct child crashed or protocol decoding failed.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


def _default_config() -> EvolutionConfig:
    # Defaults are a detached copy; no caller or shared configuration is mutated.
    path = Path(__file__).resolve().parents[3] / "configs/evolution.yaml"
    return load_evolution_config(path)


def check_output_health(
    series: pd.Series,
    expected_index: pd.Index,
    *,
    min_coverage: float = 0.70,
    min_cross_sectional_std: float = 1e-8,
) -> HealthCheckResult:
    """Check exactly the supplied region; no automatic missing-prefix exemption."""
    if (
        not 0 <= min_coverage <= 1
        or not math.isfinite(min_cross_sectional_std)
        or min_cross_sectional_std < 0
    ):
        raise ValueError("Invalid health thresholds")
    aligned = isinstance(series, pd.Series) and series.index.equals(expected_index)
    numeric = (
        isinstance(series, pd.Series)
        and pd.api.types.is_numeric_dtype(series.dtype)
        and not pd.api.types.is_bool_dtype(series.dtype)
        and not pd.api.types.is_complex_dtype(series.dtype)
    )
    problems = []
    coverage = 0.0
    nan_ratio = 1.0
    inf_count = 0
    minimum = 0.0
    if not aligned:
        problems.append("Index must exactly match expected panel")
    if not numeric:
        problems.append("Output must be a real numeric Series")
    if numeric:
        values = series.to_numpy(dtype=float, na_value=np.nan)
        coverage = float(np.isfinite(values).mean()) if len(values) else 0.0
        nan_ratio = float(np.isnan(values).mean()) if len(values) else 1.0
        inf_count = int(np.isinf(values).sum())
        if inf_count:
            problems.append("Infinite output values")
        if aligned and isinstance(expected_index, pd.MultiIndex):
            finite = series.where(np.isfinite(values))
            groups = finite.groupby(level="datetime")
            deviations = groups.std(ddof=0).loc[groups.count() >= 2]
            if not np.isfinite(deviations.to_numpy()).all():
                problems.append("Non-finite daily cross-sectional deviation (numeric overflow)")
            finite_deviations = deviations.loc[np.isfinite(deviations)]
            minimum = float(finite_deviations.min()) if len(finite_deviations) else 0.0
        if minimum <= min_cross_sectional_std:
            problems.append("No nonconstant evaluable daily cross sections")
    if coverage < min_coverage:
        problems.append("Finite output coverage below minimum")
    return HealthCheckResult(
        passed=not problems,
        index_aligned=aligned,
        is_numeric=numeric,
        coverage=coverage,
        min_cross_sectional_std=minimum,
        nan_ratio=nan_ratio,
        inf_count=inf_count,
        violations=problems,
    )


def _dynamic(
    code: str,
    df: pd.DataFrame,
    cfg: EvolutionConfig,
    deadline: float,
    history: int,
    split_date: str | None,
    atol: float,
    *,
    full_signal: pd.Series | None = None,
) -> DynamicCheckResult:
    opts = cfg.sandbox
    instruments = df.index.get_level_values("instrument")
    names = instruments.unique()
    targets = names[: opts.dynamic_sample_instruments]
    panel_dates = df.index.get_level_values("datetime")
    dates = panel_dates.unique()
    sample_dates = dates[: min(len(dates), opts.dynamic_sample_dates + 2 * history)]
    sample_mask = instruments.isin(targets) & panel_dates.isin(sample_dates)
    sample = df.loc[sample_mask]
    common: dict[str, Any] = dict(
        sample_instruments=max(1, instruments[sample_mask].nunique()),
        sample_dates=max(1, panel_dates[sample_mask].nunique()),
        atol=atol,
    )

    def check_deadline() -> None:
        if time.monotonic() >= deadline:
            raise _WorkerError("Timeout", "Overall sandbox deadline exceeded")

    def check_probe(
        panel: pd.DataFrame,
        split: pd.Timestamp,
        *,
        baseline: pd.Series | None = None,
    ) -> tuple[DynamicCheckResult, str | None]:
        """Only a consistent probe with insufficient evidence returns counts for fallback."""
        common["split_date"] = split.isoformat()
        check_deadline()
        probe_dates = panel.index.get_level_values("datetime")
        mask = probe_dates <= split
        if not mask.any() or mask.all():
            raise ValueError(
                "Split date must leave historical and future observations in the probe"
            )
        prefix = panel.loc[mask]
        full = baseline if baseline is not None else _run_worker(code, panel, cfg, deadline)
        truncated = _run_worker(code, prefix, cfg, deadline)
        perturbed = panel.copy()
        rng = np.random.default_rng(42)
        for col in perturbed:
            if col.startswith("is_"):
                perturbed.loc[~mask, col] = ~perturbed.loc[~mask, col]
            elif col != "industry":
                values = perturbed.loc[~mask, col].to_numpy()
                # Changing a column's dtype could also change calculations before the cutoff.
                changed = values * rng.uniform(2, 20, len(values))
                perturbed.loc[~mask, col] = changed.astype(values.dtype)
        altered = _run_worker(code, perturbed, cfg, deadline)
        if not (
            full.index.identical(panel.index)
            and truncated.index.identical(prefix.index)
            and altered.index.identical(panel.index)
        ):
            raise ValueError("Dynamic probe output indexes must match their inputs in order")
        values, cut_values, altered_values = (
            s.to_numpy(dtype=float, na_value=np.nan)
            for s in (full.loc[mask], truncated, altered.loc[mask])
        )
        if any(np.isinf(s).any() for s in (values, cut_values, altered_values)):
            raise ValueError("Infinite historical output in dynamic probe")

        # Warmup and missing values are exempt from evidence counts, not consistency checks.
        with np.errstate(over="ignore"):
            cut_matches = np.isclose(values, cut_values, atol=atol, rtol=0, equal_nan=True)
            altered_matches = np.isclose(values, altered_values, atol=atol, rtol=0, equal_nan=True)
            differences = np.abs(np.concatenate((values - cut_values, values - altered_values)))
        finite = differences[np.isfinite(differences)]
        bad = ~(cut_matches & altered_matches)
        result = DynamicCheckResult(
            passed=False,
            truncation_passed=bool(cut_matches.all()),
            perturbation_passed=bool(altered_matches.all()),
            max_abs_diff=float(finite.max()) if finite.size else None,
            **common,
        )
        if bad.any():
            result.first_divergent_date = probe_dates[mask][bad.argmax()].isoformat()
            return result, None

        mature = prefix.groupby(level="instrument").cumcount().to_numpy() >= history
        historical_names = prefix.index.get_level_values("instrument")
        mature_targets = mature & historical_names.isin(targets)
        joint = np.isfinite(values) & np.isfinite(cut_values) & np.isfinite(altered_values)
        required = historical_names[mature_targets].nunique()
        covered = historical_names[mature_targets & joint].nunique()
        result.passed = required > 0 and covered == required
        check_deadline()
        if result.passed:
            return result, None
        return result, (
            f"cut={split.isoformat()}, history={history}, mature_rows={mature.sum()}, "
            f"joint_finite={(mature & joint).sum()}, covered_targets={covered}/{required}"
        )

    try:
        if not math.isfinite(atol) or atol < 0 or len(sample_dates) < history + 2:
            raise ValueError("Insufficient history or invalid dynamic tolerance")
        split = (
            pd.Timestamp(split_date)
            if split_date is not None
            else sample_dates[max(history, len(sample_dates) // 2)]
        )
        if split not in sample_dates or split >= sample_dates[-1] or split < sample_dates[history]:
            raise ValueError("Split date must leave mature history and future observations")
        narrow, narrow_counts = check_probe(sample, split)
        if narrow_counts is None:
            return narrow

        error = f"Insufficient finite historical comparison: probe=narrow ({narrow_counts})"
        wide_split = split if split_date is not None else dates[max(history, len(dates) // 2)]
        if wide_split >= dates[-1]:
            narrow.error_message = error + "; wide split leaves no future"
            return narrow
        if len(sample) == len(df) and wide_split == split:
            narrow.error_message = error + "; wide probe would repeat the same input and cut"
            return narrow

        # A same-day statistic can change with membership. Only reuse the full-panel baseline.
        common.update(sample_instruments=len(names), sample_dates=len(dates))
        wide, wide_counts = check_probe(df, wide_split, baseline=full_signal)
        if wide_counts is not None:
            wide.error_message = error + f"; probe=wide ({wide_counts})"
        return wide
    except (ValueError, _WorkerError) as exc:
        return DynamicCheckResult(
            passed=False,
            truncation_passed=False,
            perturbation_passed=False,
            **common,
            error_message=str(exc)[:2000],
        )


def run_dynamic_leakage_check(
    code: str,
    df_sample: pd.DataFrame,
    *,
    split_date: str | None = None,
    atol: float = 1e-8,
) -> DynamicCheckResult:
    """Check static safety and dynamic consistency, with one bounded evidence fallback."""
    cfg = _default_config()
    deadline = time.monotonic() + cfg.sandbox.timeout_seconds
    ast_metrics, history = _analyze(code, deadline=deadline)
    try:
        if not ast_metrics.passed:
            raise ValueError("; ".join(ast_metrics.violations))
        frame = prepare_frame(df_sample)
        return _dynamic(code, frame, cfg, deadline, history, split_date, atol)
    except (ValueError, TypeError) as exc:
        return DynamicCheckResult(
            passed=False,
            truncation_passed=False,
            perturbation_passed=False,
            sample_instruments=1,
            sample_dates=1,
            atol=atol,
            error_message=str(exc)[:2000],
        )


def execute_factor_in_sandbox(
    code: str,
    df: pd.DataFrame,
    *,
    config: EvolutionConfig | None = None,
    parent_code: str | None = None,
) -> tuple[pd.Series | None, SandboxReport]:
    """Return a signal only after static, execution, dynamic and health checks pass."""
    start = time.monotonic()
    cfg = config if config is not None else _default_config()
    deadline = start + cfg.sandbox.timeout_seconds
    report = SandboxReport(passed=False, runtime_seconds=0)
    try:
        report.ast_metrics, history = _analyze(code, parent_code, deadline=deadline)
        if not report.ast_metrics.passed:
            kind = "Timeout" if time.monotonic() >= deadline else "AST"
            raise _WorkerError(kind, "; ".join(report.ast_metrics.violations))
        frame = prepare_frame(df)
        result = _run_worker(code, frame, cfg, deadline)
        report.dynamic_check = _dynamic(
            code,
            frame,
            cfg,
            deadline,
            history,
            None,
            cfg.sandbox.dynamic_atol,
            full_signal=result,
        )
        if not report.dynamic_check.passed:
            kind = "Timeout" if time.monotonic() >= deadline else "Dynamic"
            raise _WorkerError(
                kind, report.dynamic_check.error_message or "Historical output diverged"
            )
        if np.isinf(result.to_numpy()).any():
            report.health_check = check_output_health(result, frame.index)
            raise _WorkerError("Health", "Infinite output values, including warmup")
        mature = frame.groupby(level="instrument").cumcount() >= history
        # Late entrants in a dynamic universe may not complete the factor's warmup.
        if not mature.any():
            raise _WorkerError("Health", "No mature observations")
        report.health_check = check_output_health(
            result.loc[mature],
            frame.index[mature],
            min_coverage=cfg.sandbox.min_coverage,
            min_cross_sectional_std=cfg.sandbox.min_cross_sectional_std,
        )
        if not report.health_check.passed:
            raise _WorkerError("Health", "; ".join(report.health_check.violations))
        if time.monotonic() >= deadline:
            raise _WorkerError("Timeout", "Overall sandbox deadline exceeded")
        report.passed = True
        report.runtime_seconds = time.monotonic() - start
        return result, report
    except (_WorkerError, ValueError, TypeError, OSError) as exc:
        report.error_type = exc.kind if isinstance(exc, _WorkerError) else type(exc).__name__
        report.error_message = str(exc)[:2000]
        report.traceback = exc.trace if isinstance(exc, _WorkerError) else None
        report.timed_out = report.error_type == "Timeout"
        report.runtime_seconds = time.monotonic() - start
        return None, report
