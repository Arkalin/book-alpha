"""Isolated subprocess entrypoint for running a single-seed BookAlpha live demo."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv

from bookalpha.config import ExperimentConfig, load_experiment_config

from .config import CODEX_WEB_UNAVAILABLE, REPO_ROOT


def resolve_single_seed_callable(
    target: str | None = None,
) -> Callable[..., Any]:
    """Resolve the single-seed demo callable from M4 or an explicit `module:attr` target."""
    if target:
        module_name, _, attr_name = target.partition(":")
        if not module_name or not attr_name:
            raise ValueError(f"Invalid runner target {target!r}; expected 'module:callable'")
        module = importlib.import_module(module_name)
        resolved = getattr(module, attr_name)
        if not callable(resolved):
            raise TypeError(f"Runner target {target!r} is not callable")
        return cast(Callable[..., Any], resolved)

    graph_module = importlib.import_module("bookalpha.agents.graph")
    candidate = getattr(graph_module, "run_single_seed_demo", None)
    if not callable(candidate):
        raise NotImplementedError("The M4 single-seed evolution entrypoint is not installed.")
    return cast(Callable[..., Any], candidate)


def invoke_single_seed_demo(
    config: ExperimentConfig,
    *,
    exp_id: str,
    topic: str,
    runner_fn: Callable[..., Any] | None = None,
    runner_target: str | None = None,
) -> Any:
    """Only call the dedicated M4 demo entrypoint, with its topic and bounded config."""
    if config.llm.provider.protocol == "codex_oauth":
        raise ValueError(CODEX_WEB_UNAVAILABLE)
    fn = runner_fn or resolve_single_seed_callable(runner_target)
    return fn(config, exp_id=exp_id, topic=topic or None)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one BookAlpha live demo seed in isolation.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--topic", default="")
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--runner-target", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    load_dotenv(REPO_ROOT / ".env", override=False)
    overrides: dict[str, object] = {
        "base.paths.runs_dir": str(args.runs_dir),
        "evolution.budget": args.max_iterations,
        "evolution.max_iter_per_seed": args.max_iterations,
    }
    try:
        config = load_experiment_config(args.config, overrides=overrides)
        invoke_single_seed_demo(
            config,
            exp_id=args.exp_id,
            topic=args.topic,
            runner_target=args.runner_target,
        )
    except NotImplementedError as exc:
        print(f"NOT_IMPLEMENTED: {exc}", file=sys.stderr, flush=True)
        return 78
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
