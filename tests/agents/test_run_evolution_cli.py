"""Unit tests for the evolution CLI with the runtime loop stubbed out."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, call

import dotenv
import pytest
import yaml
from scripts import run_evolution

from bookalpha import config as config_module
from bookalpha.agents import graph
from bookalpha.config import ExperimentConfig
from bookalpha.utils import logging as logging_module


@pytest.fixture
def full_config_path(repo_root: Path) -> str:
    return str(repo_root / "configs" / "ablations" / "full.yaml")


@pytest.fixture
def cli_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    calls = Mock()
    calls.load_experiment_config.side_effect = config_module.load_experiment_config
    calls.run_evolution_loop.return_value = tmp_path / "run-output"
    monkeypatch.setattr(dotenv, "load_dotenv", calls.load_dotenv)
    monkeypatch.setattr(config_module, "load_experiment_config", calls.load_experiment_config)
    monkeypatch.setattr(logging_module, "configure_logging", calls.configure_logging)
    monkeypatch.setattr(graph, "run_evolution_loop", calls.run_evolution_loop)
    return calls


def test_parser_defaults() -> None:
    assert vars(run_evolution.build_parser().parse_args([])) == {
        "config": "configs/ablations/full.yaml",
        "budget": None,
        "exp_id": None,
        "resume": False,
    }


def test_parser_explicit_values() -> None:
    args = ["--config", "custom.yaml", "--budget", "9", "--exp-id", "exp1", "--resume"]
    assert vars(run_evolution.build_parser().parse_args(args)) == {
        "config": "custom.yaml",
        "budget": 9,
        "exp_id": "exp1",
        "resume": True,
    }


def test_fresh_run_loads_dotenv_applies_budget_override_and_prints_path(
    cli_calls: Mock, full_config_path: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--config", full_config_path, "--budget", "9", "--exp-id", "exp1"]

    assert run_evolution.main(args) == 0

    (config,) = cli_calls.run_evolution_loop.call_args.args
    assert isinstance(config, ExperimentConfig)
    assert config.evolution.budget == 9
    assert cli_calls.mock_calls == [
        call.load_dotenv(override=False),
        call.load_experiment_config(full_config_path, {"evolution.budget": 9}),
        call.configure_logging(level="INFO", log_file=None),
        call.run_evolution_loop(config, exp_id="exp1", resume=False),
    ]
    captured = capsys.readouterr()
    assert captured.out == f"{cli_calls.run_evolution_loop.return_value}\n"
    assert not captured.err


@pytest.mark.parametrize(
    ("ablation_name", "prefix"),
    [("full", "full"), ("../custom\\name/策略", "custom_name"), ("../策略", "run")],
)
def test_fresh_runs_generate_safe_unique_ids(
    cli_calls: Mock,
    full_config_path: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ablation_name: str,
    prefix: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    clock = Mock()
    clock.now.return_value = datetime(2026, 12, 8, 15, 49, tzinfo=UTC)
    monkeypatch.setattr(run_evolution, "datetime", clock)
    config_path = tmp_path / "custom.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"includes": [full_config_path], "evolution": {"ablation_name": ablation_name}}
        ),
        encoding="utf-8",
    )

    assert run_evolution.main(["--config", str(config_path)]) == 0
    assert run_evolution.main(["--config", str(config_path)]) == 0

    first_call, second_call = cli_calls.run_evolution_loop.call_args_list
    for loop_call in (first_call, second_call):
        exp_id = loop_call.kwargs["exp_id"]
        assert re.fullmatch(r"[A-Za-z0-9._-]+", exp_id)
        assert exp_id.startswith(f"{prefix}_20261208_154900_")
        assert loop_call.kwargs["resume"] is False
    assert first_call.kwargs["exp_id"] != second_call.kwargs["exp_id"]
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("exp_id_args", [[], ["--exp-id", ""], ["--exp-id", "  "]])
def test_resume_requires_exp_id(
    cli_calls: Mock, capsys: pytest.CaptureFixture[str], exp_id_args: list[str]
) -> None:
    assert run_evolution.main(["--resume", *exp_id_args]) == 2

    captured = capsys.readouterr()
    assert "--exp-id is required when --resume is set" in captured.err
    assert not captured.out
    assert cli_calls.mock_calls == [call.load_dotenv(override=False)]


@pytest.mark.parametrize("budget", ["0", "-1"])
def test_budget_must_be_positive(
    cli_calls: Mock, capsys: pytest.CaptureFixture[str], budget: str
) -> None:
    assert run_evolution.main(["--budget", budget]) == 2

    assert "--budget must be a positive integer" in capsys.readouterr().err
    assert cli_calls.mock_calls == [call.load_dotenv(override=False)]


def test_resume_forwards_exp_id_without_budget_override(
    cli_calls: Mock, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    monkeypatch.chdir(repo_root)

    assert run_evolution.main(["--resume", "--exp-id", "exp1"]) == 0

    cli_calls.load_experiment_config.assert_called_once_with("configs/ablations/full.yaml", None)
    (config,) = cli_calls.run_evolution_loop.call_args.args
    cli_calls.run_evolution_loop.assert_called_once_with(config, exp_id="exp1", resume=True)


def test_config_error_exits_without_running_evolution(
    cli_calls: Mock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "missing-config.yaml"

    assert run_evolution.main(["--config", str(config_path)]) == 1

    captured = capsys.readouterr()
    assert config_path.name in captured.err
    assert not captured.out
    cli_calls.configure_logging.assert_not_called()
    cli_calls.run_evolution_loop.assert_not_called()


@pytest.mark.parametrize(
    ("exp_id", "error"),
    [
        ("../escape", ValueError("Unsafe experiment identifier")),
        ("exp1", FileExistsError("Experiment directory already exists")),
        ("exp1", RuntimeError("Evolution runtime failed")),
    ],
)
def test_loop_errors_are_reported(
    cli_calls: Mock,
    full_config_path: str,
    capsys: pytest.CaptureFixture[str],
    exp_id: str,
    error: Exception,
) -> None:
    cli_calls.run_evolution_loop.side_effect = error

    assert run_evolution.main(["--config", full_config_path, "--exp-id", exp_id]) == 1

    assert cli_calls.run_evolution_loop.call_args.kwargs["exp_id"] == exp_id
    captured = capsys.readouterr()
    assert str(error) in captured.err
    assert not captured.out


def test_interrupt_exits_cleanly(
    cli_calls: Mock, full_config_path: str, capsys: pytest.CaptureFixture[str]
) -> None:
    cli_calls.run_evolution_loop.side_effect = KeyboardInterrupt

    assert run_evolution.main(["--config", full_config_path]) == 130

    captured = capsys.readouterr()
    assert "interrupted" in captured.err
    assert not captured.out
