"""Review reproductions: leakage outside a sampled prefix and bounded static work."""

import time

import numpy as np
import pandas as pd
import pytest

from bookalpha.sandbox.ast_checker import _analyze, check_factor_ast
from bookalpha.sandbox.runner import check_output_health, execute_factor_in_sandbox
from bookalpha.schemas import SandboxReport


@pytest.fixture
def long_panel():
    from bookalpha.config import load_experiment_config
    from bookalpha.testing.market import load_market_data

    source = load_market_data(load_experiment_config("configs/ablations/full.yaml").base)
    names = source.index.get_level_values("instrument").unique()
    dates = pd.bdate_range("2019-01-01", periods=256)
    index = pd.MultiIndex.from_product([dates, names], names=["datetime", "instrument"])
    data = {col: np.tile(source[col].iloc[: len(names)].to_numpy(), len(dates)) for col in source}
    result = pd.DataFrame(data, index=index)
    rng = np.random.default_rng(7)
    result["close"] = result.open * rng.uniform(0.9, 1.1, len(result))
    return result


@pytest.mark.parametrize(
    "argument",
    [
        'fill_method="bfill"',
        'fill_method="backfill"',
        '1,"bfill"',
        "fill_method=method",
        'fill_method="unknown"',
    ],
)
def test_pct_change_requires_proven_causal_fill(argument):
    code = (
        'def compute_factor(df):\n    method="bfill"\n'
        f'    return df.close.groupby(level="instrument").pct_change({argument})'
    )
    assert not check_factor_ast(code).passed


@pytest.mark.parametrize("argument", ["fill_method=None", 'fill_method="ffill"', '1,"pad"'])
def test_pct_change_trailing_fill_stays_supported(argument):
    code = (
        'def compute_factor(df):\n    return df.close.groupby(level="instrument").pct_change('
        + argument
        + ")"
    )
    result = check_factor_ast(code)
    assert result.passed, result.violations


@pytest.mark.parametrize("kind", ["bfill", "dot", "merged_dates"])
@pytest.mark.parametrize("cut_position", [130, 230])
def test_future_only_edits_change_reference_but_sandbox_rejects(long_panel, kind, cut_position):
    frame = long_panel.copy()
    dates = frame.index.get_level_values("datetime")
    cut = dates.unique()[cut_position]
    day = cut.date().isoformat()
    if kind == "bfill":
        frame.loc[(cut, frame.index.get_level_values("instrument")[0]), "close"] = np.nan
        code = (
            "def compute_factor(df):\n"
            '    return df.close.groupby(level="instrument").pct_change(fill_method="bfill")'
        )

        def reference(df):
            filled = df.close.groupby(level="instrument").bfill()
            return filled / filled.groupby(level="instrument").shift(1) - 1
    elif kind == "dot":
        code = (
            'def compute_factor(df):\n    dt=df.index.get_level_values("datetime")\n'
            f'    future=df.close @ df.open.where(dt>"{day}",0)\n'
            "    return df.close+df.volume*future"
        )

        def reference(df):
            dt = df.index.get_level_values("datetime")
            return df.close + df.volume * (df.close @ df.open.where(dt > cut, 0))
    else:
        code = (
            'def compute_factor(df):\n    dt=df.index.get_level_values("datetime")\n'
            f'    key=dt.where(dt<"{day}","{day}")\n'
            "    return df.close.groupby(key).rank(pct=True)"
        )

        def reference(df):
            dt = df.index.get_level_values("datetime")
            return df.close.groupby(dt.where(dt < cut, cut)).rank(pct=True)

    changed = frame.copy()
    changed.loc[dates > cut, "close"] *= 50
    assert not np.allclose(
        reference(frame).loc[dates <= cut], reference(changed).loc[dates <= cut], equal_nan=True
    )
    signal, report = execute_factor_in_sandbox(code, frame)
    assert signal is None and report.error_type == "AST", report.model_dump()


def test_transformed_dates_do_not_certify_date_local_groups():
    for transform in ['where(dt<"2020-01-01","2020-01-01")', 'astype("str")', 'round("D")']:
        code = (
            'def compute_factor(df):\n    dt=df.index.get_level_values("datetime")\n'
            "    key=dt." + transform + "\n    return df.close.groupby(key).rank(pct=True)"
        )
        assert not check_factor_ast(code).passed
    code = (
        'def compute_factor(df):\n    dt=df.index.get_level_values("datetime")\n'
        "    return df.close.groupby(dt.copy()).rank(pct=True)"
    )
    assert check_factor_ast(code).passed


@pytest.mark.parametrize("grouping", ['dt,level="datetime"', 'dt,0,"datetime"'])
def test_by_mapping_cannot_override_level_proof(grouping):
    code = (
        'def compute_factor(df):\n    dt=df.index.get_level_values("datetime")\n'
        f"    return df.close.groupby({grouping}).rank(pct=True)"
    )
    assert not check_factor_ast(code).passed


def expanding_helpers(layers):
    pieces = ["def f0(x):\n    return x"]
    pieces.extend(f"def f{i}(x):\n    return f{i - 1}(x)+f{i - 1}(x)" for i in range(1, layers + 1))
    pieces.append(f"def compute_factor(df):\n    return f{layers}(df.close)")
    return "\n".join(pieces)


def test_small_ast_exponential_expansion_is_bounded():
    started = time.monotonic()
    report = check_factor_ast(expanding_helpers(18))
    assert not report.passed and "budget" in report.violations[0].lower()
    assert time.monotonic() - started < 2


def test_static_analysis_honors_supplied_deadline():
    report, _ = _analyze(
        "def compute_factor(df):\n    return df.close", deadline=time.monotonic() - 1
    )
    assert not report.passed and "deadline" in report.violations[0].lower()


def test_overflowing_deviation_fails_with_serializable_report(long_panel):
    result = check_output_health(long_panel.close * 1e200, long_panel.index)
    assert not result.passed and np.isfinite(result.min_cross_sectional_std)
    report = SandboxReport(passed=False, runtime_seconds=0, health_check=result)
    assert SandboxReport.model_validate_json(report.model_dump_json()) == report


def test_static_budget_applies_before_worker_entry(long_panel, monkeypatch):
    from bookalpha.sandbox import runner

    def never_run(*args, **kwargs):
        raise AssertionError("Over-budget static work reached a worker")

    monkeypatch.setattr(runner, "_run_worker", never_run)
    signal, report = runner.execute_factor_in_sandbox(expanding_helpers(18), long_panel)
    assert signal is None and report.error_type == "AST"
    assert "budget" in report.error_message.lower()
