"""Real disposable workers plus independently tested dynamic/health failure paths."""

import re
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bookalpha.agents.prompts import get_role_prompt
from bookalpha.config import load_experiment_config
from bookalpha.sandbox import quant_ops, runner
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


@pytest.fixture
def peer_panel():
    dates = pd.date_range("2020-01-01", periods=12)
    instruments = [f"S{i:02d}" for i in range(50)]
    index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
    panel = pd.DataFrame(100.0, index=index, columns=AVAILABLE_FIELDS)
    panel["close"] += np.tile(np.arange(50), len(dates))
    panel["industry"] = np.tile([f"G{i % 10}" for i in range(50)], len(dates))
    panel["is_suspended"] = False
    panel["is_limit_down"] = pd.array([False] * len(panel), dtype="boolean")
    panel["is_limit_up"] = panel.is_limit_down.copy()
    panel.loc[(dates[1], "S00"), "is_limit_up"] = pd.NA
    panel.loc[(dates[2], "S01"), "industry"] = None
    panel.loc[(dates[3], "S02"), "open"] = np.nan
    return panel


def test_coder_peer_example_passes_real_sandbox(peer_panel, config):
    fence = "```"
    (example,) = re.findall(
        rf"^{fence}python\n(.*?)^{fence}$", get_role_prompt("coder"), flags=re.M | re.S
    )
    expected = pd.Series(np.nan, index=peer_panel.index)
    # With open == vwap, the two-leg example simplifies to negative demeaned log(close/vwap).
    for _, group in peer_panel.groupby(["datetime", "industry"]):
        active = group.loc[group.is_limit_up.eq(False).fillna(False) & group.open.notna()]
        if len(active) >= 5:
            second = np.log(active.close / active.vwap)
            expected.loc[active.index] = second.mean() - second
    first_thirty = peer_panel.index.get_level_values("instrument") < "S30"
    assert peer_panel.loc[first_thirty].groupby(["datetime", "industry"]).size().max() == 3
    signal, report = runner.execute_factor_in_sandbox(example, peer_panel, config=config)
    assert report.passed, report.model_dump()
    assert report.ast_metrics.passed and report.health_check.passed
    assert report.dynamic_check.sample_instruments == 50
    pd.testing.assert_series_equal(signal, expected, check_names=False)
    dates = peer_panel.index.get_level_values("datetime").unique()
    assert signal.xs(dates[0]).notna().all()
    assert signal.xs(dates[1]).loc[["S00", "S10", "S20", "S30", "S40"]].isna().all()
    assert np.isnan(signal.loc[(dates[2], "S01")])
    assert np.isnan(signal.loc[(dates[3], "S02")])


def test_adjacent_market_returns_with_peer_medians_pass_real_sandbox(peer_panel, config):
    dates = peer_panel.index.get_level_values("datetime").unique()
    instruments = peer_panel.index.get_level_values("instrument").unique()
    peer_panel["close"] = 100 + np.repeat(np.arange(len(dates)), len(instruments)) * np.tile(
        np.arange(1, 1 + len(instruments)), len(dates)
    )
    peer_panel = peer_panel.drop((dates[3], "S03"))
    peer_panel.loc[(dates[3], "S02"), "close"] = np.nan
    peer_panel.loc[(dates[3], "S04"), "industry"] = "singleton"
    code = (
        "from bookalpha.sandbox.quant_ops import (\n"
        "    cs_group_median, cs_median, ts_delay, ts_delta, ts_trading_day_index\n"
        ")\n"
        "def compute_factor(df):\n"
        "    v = df.close\n"
        "    adjacent = ts_delta(ts_trading_day_index(v), 1) == 1\n"
        "    ok = ((df.is_limit_up == 0) & ~df.is_suspended).fillna(False)\n"
        "    ret = (v / ts_delay(v, 1) - 1).where(adjacent & ok)\n"
        "    return ret - cs_median(ret) - cs_group_median(ret, df.industry)\n"
    )
    signal, report = runner.execute_factor_in_sandbox(code, peer_panel, config=config)
    assert report.passed, report.model_dump()
    assert report.ast_metrics.passed and report.health_check.passed
    assert report.dynamic_check.truncation_passed and report.dynamic_check.perturbation_passed
    assert report.dynamic_check.max_abs_diff == 0
    assert report.health_check.inf_count == 0

    expected = pd.Series(np.nan, index=peer_panel.index)
    for previous, day in zip(dates[:-1], dates[1:], strict=True):
        current = peer_panel.xs(day)
        previous_close = peer_panel.xs(previous).close.reindex(current.index)
        ret = (current.close / previous_close - 1).where(current.is_limit_up.eq(False))
        for _, rows in current.groupby("industry"):
            peers = ret.loc[rows.index]
            expected.loc[pd.IndexSlice[day, rows.index]] = (
                peers - ret.median() - peers.median()
            ).to_numpy()
    pd.testing.assert_series_equal(signal, expected, check_exact=True)
    assert np.isnan(signal.loc[(dates[1], "S00")])  # Unknown limit flag.
    assert np.isnan(signal.loc[(dates[2], "S01")])  # Missing group key.
    assert np.isnan(signal.loc[(dates[4], "S02")])  # Missing previous close.
    assert np.isnan(signal.loc[(dates[4], "S03")])  # Previous observed row skips a market date.
    assert np.isfinite(signal.loc[(dates[5], "S03")])
    assert np.isfinite(signal.loc[(dates[3], "S04")])  # Singleton industry.


def _peer_output(df, min_peers=5):
    groups = df.close.groupby(["datetime", df.industry])
    return (df.close - groups.transform("mean")).where(groups.transform("count") >= min_peers)


@pytest.mark.parametrize("min_peers", [1, 5])
def test_dynamic_probe_cost_and_distinct_peer_baselines(peer_panel, config, monkeypatch, min_peers):
    config.sandbox.dynamic_sample_dates = 6
    calls = []

    def worker(code, df, cfg, deadline):
        assert cfg is config
        result = _peer_output(df, min_peers)
        calls.append((df.copy(), deadline, result))
        return result

    monkeypatch.setattr(runner, "_run_worker", worker)
    signal, report = runner.execute_factor_in_sandbox(SPREAD, peer_panel, config=config)
    assert report.passed, report.model_dump()
    assert len({deadline for _, deadline, _ in calls}) == 1
    pd.testing.assert_series_equal(signal, calls[0][2])
    dates = peer_panel.index.get_level_values("datetime").unique()
    assert [len(df) for df, _, _ in calls[:4]] == [600, 180, 120, 180]
    if min_peers == 1:
        assert len(calls) == 4
        assert report.dynamic_check.split_date == dates[3].isoformat()
        assert calls[0][2].iloc[0] != calls[1][2].iloc[0]
    else:
        assert calls[1][2].isna().all()
        assert [len(df) for df, _, _ in calls[4:]] == [350, 600]
        assert calls[4][0].index.get_level_values("datetime").max() == dates[6]
        assert report.dynamic_check.split_date == dates[6].isoformat()
        retained = calls[4][0].index
        pd.testing.assert_frame_equal(calls[0][0].loc[retained], calls[5][0].loc[retained])


@pytest.mark.parametrize("mismatch", ["number", "nan-mask", "inf", "index"])
def test_narrow_probe_failure_cannot_fall_back(peer_panel, config, monkeypatch, mismatch):
    call_count = 0

    def worker(code, df, cfg, deadline):
        nonlocal call_count
        call_count += 1
        result = _peer_output(df)
        if mismatch == "number":
            result.iloc[0] = 3.0 if call_count == 2 else 1.0
        elif call_count == 2:
            if mismatch == "index":
                return result.iloc[::-1]
            result.iloc[0] = np.inf if mismatch == "inf" else 1.0
        return result

    monkeypatch.setattr(runner, "_run_worker", worker)
    report = runner._dynamic(
        SPREAD, prepare_frame(peer_panel), config, time.monotonic() + 30, 1, None, 1e-8
    )
    assert call_count == 3 and not report.passed
    if mismatch in {"number", "nan-mask"}:
        assert report.first_divergent_date == peer_panel.index[0][0].isoformat()
        assert not report.truncation_passed and report.perturbation_passed
        assert report.max_abs_diff == (2.0 if mismatch == "number" else None)
    else:
        assert not report.first_divergent_date
        assert {"inf": "Infinite historical", "index": "indexes must match"}[mismatch] in (
            report.error_message
        )


@pytest.mark.parametrize("arm", ["truncated", "perturbed"])
def test_wide_probe_compares_non_target_history(peer_panel, config, monkeypatch, arm):
    calls = 0
    location = (peer_panel.index[0][0], "S40")  # Outside the original 30.

    def worker(code, df, cfg, deadline):
        nonlocal calls
        calls += 1
        result = _peer_output(df)
        if calls == (5 if arm == "truncated" else 6):
            result.loc[location] += 2.0
        return result

    monkeypatch.setattr(runner, "_run_worker", worker)
    signal, report = runner.execute_factor_in_sandbox(SPREAD, peer_panel, config=config)
    assert signal is None and report.error_type == "Dynamic"
    dynamic = report.dynamic_check
    assert calls == 6 and dynamic.sample_instruments == 50 and not dynamic.passed
    assert dynamic.first_divergent_date == location[0].isoformat()
    assert dynamic.truncation_passed == (arm != "truncated")
    assert dynamic.perturbation_passed == (arm != "perturbed")
    assert dynamic.max_abs_diff == pytest.approx(2)


@pytest.mark.parametrize("missing", ["all", "one", "none"])
def test_wide_probe_requires_each_mature_target_at_explicit_cut(
    peer_panel, config, monkeypatch, missing
):
    calls = []
    dates = peer_panel.index.get_level_values("datetime").unique()
    cut = dates[2]

    def worker(code, df, cfg, deadline):
        calls.append(df.index)
        result = _peer_output(df)
        if missing == "all":
            result[:] = np.nan
        elif missing == "one":
            result.loc[pd.IndexSlice[:, "S01"]] = np.nan
        return result

    monkeypatch.setattr(runner, "_default_config", lambda: config)
    monkeypatch.setattr(runner, "_run_worker", worker)
    report = runner.run_dynamic_leakage_check(SPREAD, peer_panel, split_date=cut.isoformat())
    assert len(calls) == 6 and report.split_date == cut.isoformat()
    for prefix in (calls[1], calls[4]):
        assert prefix.get_level_values("datetime").max() == cut
    assert report.truncation_passed and report.perturbation_passed
    if missing == "none":
        assert report.passed and report.error_message is None
    else:
        assert not report.passed and report.first_divergent_date is None
        assert report.error_message.startswith("Insufficient finite historical comparison")
        assert "probe=narrow" in report.error_message and "probe=wide" in report.error_message
        assert f"covered_targets={0 if missing == 'all' else 29}/30" in report.error_message


def test_identical_wide_probe_does_not_repeat(peer_panel, config, monkeypatch):
    config.sandbox.dynamic_sample_instruments = 50
    calls = []

    def worker(code, df, cfg, deadline):
        calls.append(df.index)
        return pd.Series(np.nan, index=df.index)

    monkeypatch.setattr(runner, "_run_worker", worker)
    signal, report = runner.execute_factor_in_sandbox(SPREAD, peer_panel, config=config)
    assert len(calls) == 4 and signal is None
    assert report.error_message.startswith("Insufficient finite historical comparison")
    assert "repeat" in report.error_message


@pytest.mark.parametrize("expire_after", [4, 6])
def test_fallback_shares_overall_deadline(peer_panel, config, monkeypatch, expire_after):
    start = now = time.monotonic()
    calls = []

    def worker(code, df, cfg, deadline):
        nonlocal now
        calls.append(deadline)
        if len(calls) == expire_after:
            now = deadline
        return _peer_output(df)

    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(runner, "_run_worker", worker)
    signal, report = runner.execute_factor_in_sandbox(SPREAD, peer_panel, config=config)
    assert calls == [start + config.sandbox.timeout_seconds] * expire_after
    assert signal is None and report.timed_out and not report.dynamic_check.passed


def test_wide_probe_warmup_ignores_late_entry_but_health_still_rejects(
    peer_panel, config, monkeypatch
):
    code = (
        "from bookalpha.sandbox.quant_ops import ts_delay, ts_mean\n"
        "def compute_factor(df):\n"
        "    return ts_delay(ts_mean(df.close,120),2).where(df.volume > 100)"
    )
    dates = pd.date_range("2020-01-01", periods=700)
    index = pd.MultiIndex.from_product([dates, ["S00", "S01", "S02"]], names=peer_panel.index.names)
    panel = peer_panel.iloc[:3].droplevel("datetime").reindex(index, level="instrument")
    observed_dates = panel.index.get_level_values("datetime")
    late = panel.index.get_level_values("instrument") == "S02"
    panel = panel.loc[~late | observed_dates.isin(dates[340:342])].copy()
    panel["volume"] = np.where(panel.index.get_level_values("datetime") >= dates[320], 200, 100)

    def worker(code, df, cfg, deadline):
        return quant_ops.ts_delay(quant_ops.ts_mean(df.close, 120), 2).where(df.volume > 100)

    monkeypatch.setattr(runner, "_run_worker", worker)
    signal, report = runner.execute_factor_in_sandbox(code, panel, config=config)
    assert (report.dynamic_check.split_date, report.dynamic_check.sample_dates) == (
        dates[350].isoformat(),
        700,
    )
    assert report.ast_metrics.passed and report.dynamic_check.passed
    assert signal is None and report.error_type == "Health"
    assert report.health_check.coverage == pytest.approx((700 - 320) / (700 - 121))


@pytest.mark.parametrize("expression", ["len(df)", 'df.close.unstack("instrument")'])
def test_resumption_programs_are_rejected_without_worker(
    peer_panel, config, monkeypatch, expression
):
    def worker(*args):
        pytest.fail("AST-rejected program reached the worker")

    monkeypatch.setattr(runner, "_run_worker", worker)
    signal, report = runner.execute_factor_in_sandbox(
        "def compute_factor(df):\n    return " + expression, peer_panel, config=config
    )
    assert signal is None and report.error_type == "AST"


def test_first_day_after_suspension_is_too_sparse_for_health(peer_panel):
    dates = peer_panel.index.get_level_values("datetime").unique()
    for length in range(1, 6):
        peer_panel.loc[pd.IndexSlice[dates[1 : length + 1], f"S{length:02d}"], "is_suspended"] = (
            True
        )
    suspended = peer_panel.is_suspended
    event = suspended.groupby(level="instrument").shift(fill_value=False) & ~suspended
    signal = peer_panel.close.where(event)
    assert event.sum() == 5
    mature = peer_panel.groupby(level="instrument").cumcount() >= 1
    health = runner.check_output_health(signal.loc[mature], peer_panel.index[mature])
    assert not health.passed and health.coverage == pytest.approx(5 / 550)
    assert health.coverage < 0.70


def test_unlock_signal_with_non_events_at_zero_fails_daily_variance(peer_panel):
    dates = peer_panel.index.get_level_values("datetime").unique()
    peer_panel.loc[(dates[0], ["S00", "S01", "S02"]), "is_limit_up"] = True
    peer_panel.loc[(dates[0], "S03"), "is_limit_up"] = pd.NA
    flags = peer_panel.is_limit_up
    previous = flags.groupby(level="instrument").shift()
    event = (previous & (flags == 0)).fillna(False)
    benchmark = peer_panel.vwap.copy()
    benchmark.loc[(dates[1], "S02")] = np.nan
    signal = (peer_panel.close - benchmark).where(event, 0)
    assert signal.loc[(dates[1], "S01")] == 1
    assert np.isnan(signal.loc[(dates[1], "S02")])
    assert not event.loc[(dates[1], "S03")]
    health = runner.check_output_health(signal.loc[dates[1] :], peer_panel.loc[dates[1] :].index)
    assert health.coverage > 0.70 and health.min_cross_sectional_std == 0
    assert not health.passed
