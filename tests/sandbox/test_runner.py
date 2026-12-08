"""Real disposable workers plus independently tested dynamic/health failure paths."""

import time

import numpy as np
import pandas as pd
import pytest

from bookalpha.config import load_experiment_config
from bookalpha.sandbox import runner
from bookalpha.sandbox._protocol import decode_frame, dumps, encode_frame, prepare_frame
from bookalpha.schemas import AVAILABLE_FIELDS, SandboxReport
from bookalpha.testing import market

SPREAD = "def compute_factor(df):\n    return df.close-df.vwap"


@pytest.fixture
def config():
    return load_experiment_config("configs/ablations/full.yaml").evolution


@pytest.fixture
def frame():
    return market.load_market_data(load_experiment_config("configs/ablations/full.yaml").base)


def test_private_primitive_protocol(frame):
    frame["label"] = 999
    frame.attrs = {"secret": "not for worker"}
    private = prepare_frame(frame)
    assert tuple(private.columns) == AVAILABLE_FIELDS and not private.attrs
    decoded = decode_frame(encode_frame(private))
    pd.testing.assert_frame_equal(decoded, private)
    decoded.iloc[0, 0] = 999
    assert frame.iloc[0, 0] != 999
    bad = frame.copy()
    bad["industry"] = [object()] * len(bad)
    with pytest.raises(ValueError, match="primitive"):
        prepare_frame(bad)
    with pytest.raises(ValueError):
        dumps({"bad": float("inf")})


def test_real_success_and_failure(frame, config, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "must-not-be-inherited")
    signal, report = runner.execute_factor_in_sandbox(SPREAD, frame, config=config)
    assert report.passed, report.model_dump()
    assert report.ast_metrics.passed and report.dynamic_check.passed and report.health_check.passed
    pd.testing.assert_series_equal(signal, frame.close - frame.vwap, check_names=False)
    assert SandboxReport.model_validate_json(report.model_dump_json()) == report
    for code in (
        "def compute_factor(df):\n    return df.close.shift(-1)",
        "def compute_factor(df):\n    return 1/0",
        "def compute_factor(df):\n    return df.close*0",
        "def compute_factor(df):\n    return 3",
    ):
        result, failed = runner.execute_factor_in_sandbox(code, frame, config=config)
        assert result is None and not failed.passed and failed.error_type


def test_worker_imports_warmup_and_deadline(frame, config):
    code = (
        "import numpy as np\nimport pandas as pd\n"
        "from bookalpha.sandbox import quant_ops as ops\n"
        "def compute_factor(df):\n    return ops.ts_mean(np.log(df.close), 20)"
    )
    result, report = runner.execute_factor_in_sandbox(code, frame, config=config)
    assert report.passed, report.model_dump()
    assert result.index.equals(frame.index)
    assert result.groupby(level="instrument").head(19).isna().all()
    assert report.health_check.coverage == 1
    tiny = config.model_copy(deep=True)
    tiny.sandbox.timeout_seconds = 0.01
    before = time.monotonic()
    result, report = runner.execute_factor_in_sandbox(SPREAD, frame, config=tiny)
    assert result is None and report.timed_out and time.monotonic() - before < 3
    tiny.sandbox.timeout_seconds = 30
    tiny.sandbox.memory_limit_mb = 1
    result, report = runner.execute_factor_in_sandbox(SPREAD, frame, config=tiny)
    assert result is None and report.error_type == "MemoryLimit"
    result, report = runner.execute_factor_in_sandbox(SPREAD, frame, config=config)
    assert report.passed, report.model_dump()


def test_import_hook_and_output_types(frame, config):
    code = (
        "from numpy import log\nfrom math import sqrt\nimport scipy.stats as stats\n"
        "import pandas as pd\n"
        "def compute_factor(df):\n"
        "    return pd.Series(stats.norm.cdf(log(df.close)),index=df.index)/sqrt(2)"
    )
    result, report = runner.execute_factor_in_sandbox(code, frame, config=config)
    assert report.passed, report.model_dump()
    for expr in ("df.close>df.open", "df", 'df.close.astype("object")', "df.close*1e309"):
        result, report = runner.execute_factor_in_sandbox(
            "def compute_factor(df):\n    return " + expr, frame, config=config
        )
        assert result is None and not report.passed


def test_health_exact_region(frame):
    s = frame.close - frame.vwap
    assert runner.check_output_health(s, frame.index).passed
    for value in (s.iloc[1:], s.iloc[::-1], s.astype(object), s > 0, s.astype(complex), s * 0):
        assert not runner.check_output_health(value, frame.index).passed
    missing = s.copy()
    missing.iloc[: len(s) // 2] = np.nan
    assert not runner.check_output_health(missing, frame.index).passed
    infinite = s.copy()
    infinite.iloc[0] = np.inf
    assert runner.check_output_health(infinite, frame.index).inf_count == 1
    assert not runner.check_output_health(infinite, frame.index).passed


def test_dynamic_independently_catches_leak(frame, config, monkeypatch):
    def lookahead(code, df, cfg, deadline):
        return df.close.groupby(level="instrument").shift(-1)

    monkeypatch.setattr(runner, "_run_worker", lookahead)
    report = runner._dynamic(
        SPREAD, prepare_frame(frame), config, time.monotonic() + 30, 0, None, 1e-8
    )
    assert not report.passed and report.first_divergent_date and report.max_abs_diff > 0
    assert not report.truncation_passed and not report.perturbation_passed

    def empty(code, df, cfg, deadline):
        return pd.Series(np.nan, index=df.index)

    monkeypatch.setattr(runner, "_run_worker", empty)
    report = runner._dynamic(
        SPREAD, prepare_frame(frame), config, time.monotonic() + 30, 0, None, 1e-8
    )
    assert not report.passed and "finite" in report.error_message


def test_dynamic_boolean_and_zero_relative_tolerance(frame, config, monkeypatch):
    def boolean_leak(code, df, cfg, deadline):
        return df.is_limit_up.groupby(level="instrument").shift(-1).astype(float)

    monkeypatch.setattr(runner, "_run_worker", boolean_leak)
    report = runner._dynamic(
        SPREAD, prepare_frame(frame), config, time.monotonic() + 30, 0, None, 1e-8
    )
    assert not report.perturbation_passed

    def subtle(code, df, cfg, deadline):
        return pd.Series(1e9 + len(df) * 1e-5, index=df.index)

    monkeypatch.setattr(runner, "_run_worker", subtle)
    report = runner._dynamic(
        SPREAD, prepare_frame(frame), config, time.monotonic() + 30, 0, None, 1e-8
    )
    assert not report.truncation_passed


def test_dynamic_public_entry_and_unavailable_supervision(frame, config, monkeypatch):
    illegal = "def compute_factor(df):\n    return df.close.shift(-1)"
    assert not runner.run_dynamic_leakage_check(illegal, frame).passed
    assert not runner.run_dynamic_leakage_check(SPREAD, frame, split_date="2050-01-01").passed

    def unavailable(pid):
        raise OSError("unavailable")

    monkeypatch.setattr(runner, "_rss", unavailable)
    result, report = runner.execute_factor_in_sandbox(SPREAD, frame, config=config)
    assert result is None and report.error_type == "ResourceLimit"


def test_worker_crash_and_protocol_cleanup(frame, config, monkeypatch):
    actual = runner.subprocess.Popen

    def corrupt(args, **kwargs):
        if args[0] != runner.sys.executable:
            return actual(args, **kwargs)
        return actual([args[0], "-I", "-c", 'print("bad response")'], **kwargs)

    monkeypatch.setattr(runner.subprocess, "Popen", corrupt)
    with pytest.raises(runner._WorkerError, match="Invalid worker response"):
        runner._run_worker(SPREAD, prepare_frame(frame), config, time.monotonic() + 30)

    def crash(args, **kwargs):
        if args[0] != runner.sys.executable:
            return actual(args, **kwargs)
        return actual([args[0], "-I", "-c", "raise SystemExit(5)"], **kwargs)

    monkeypatch.setattr(runner.subprocess, "Popen", crash)
    with pytest.raises(runner._WorkerError, match="Worker exited"):
        runner._run_worker(SPREAD, prepare_frame(frame), config, time.monotonic() + 30)


@pytest.mark.skipif(runner.sys.platform != "linux", reason="Linux kernel limits only")
def test_linux_kernel_limits():
    import subprocess
    import sys

    program = (
        "from bookalpha.sandbox._worker import _limits\n"
        "import resource\n"
        "_limits(256,3)\n"
        "assert resource.getrlimit(resource.RLIMIT_AS)==(256*1024**2,)*2\n"
        "try:\n    bytearray(512*1024**2)\n"
        'except MemoryError:\n    print("enforced")\n'
        'else:\n    raise AssertionError("memory limit ignored")\n'
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", program], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "enforced"
    cpu = "from bookalpha.sandbox._worker import _limits\n_limits(1024,1)\nwhile True:\n    pass\n"
    result = subprocess.run(
        [sys.executable, "-I", "-c", cpu], capture_output=True, text=True, timeout=15
    )
    assert result.returncode in (-9, -24), result.stderr


def test_guarded_future_branch_rejected_before_any_worker(frame, config, monkeypatch):
    code = (
        "def compute_factor(df):\n"
        '    if "2023-12-29" in df.index.get_level_values("datetime"):\n'
        '        return df.close+df.volume*df.close.loc[("2023-12-29","S00")]\n'
        "    return df.close\n"
    )

    def must_not_execute(*args, **kwargs):
        raise AssertionError("Unreviewed branch reached worker")

    monkeypatch.setattr(runner, "_run_worker", must_not_execute)
    signal, report = runner.execute_factor_in_sandbox(code, frame, config=config)
    assert signal is None and report.error_type == "AST" and not report.ast_metrics.passed


def test_causal_where_mask_still_executes(frame, config):
    code = (
        "def compute_factor(df):\n"
        "    return df.close.where((df.close>df.open)&(~df.is_suspended), -df.close)"
    )
    signal, report = runner.execute_factor_in_sandbox(code, frame, config=config)
    assert report.passed, report.model_dump()
    expected = frame.close.where((frame.close > frame.open) & (~frame.is_suspended), -frame.close)
    pd.testing.assert_series_equal(signal, expected, check_names=False)
