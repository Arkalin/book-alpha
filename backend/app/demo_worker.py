"""Isolated subprocess entrypoint for running a single-seed BookAlpha live demo."""

from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from bookalpha.config import ExperimentConfig, load_experiment_config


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
    for candidate_name in ("run_single_seed_demo", "run_demo_seed", "run_evolution_loop"):
        candidate = getattr(graph_module, candidate_name, None)
        if callable(candidate):
            return cast(Callable[..., Any], candidate)
    raise NotImplementedError("No single-seed evolution entrypoint found in bookalpha.agents.graph")


def invoke_single_seed_demo(
    config: ExperimentConfig,
    *,
    exp_id: str,
    topic: str,
    max_iterations: int,
    runner_fn: Callable[..., Any] | None = None,
    runner_target: str | None = None,
) -> Any:
    """Invoke a single-seed evolution entrypoint, passing `topic` and single-seed bounds.

    This adapter sets `BOOKALPHA_DEMO_TOPIC` and forwards `topic`, `max_iterations`,
    `max_seeds=1`, or `single_seed=True` whenever the resolved M4 callable accepts them.
    """
    fn = runner_fn or resolve_single_seed_callable(runner_target)
    os.environ["BOOKALPHA_DEMO_TOPIC"] = topic

    params = inspect.signature(fn).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: dict[str, Any] = {}
    if "exp_id" in params or accepts_var_kw:
        kwargs["exp_id"] = exp_id
    if "resume" in params:
        kwargs["resume"] = False
    if "topic" in params or accepts_var_kw:
        kwargs["topic"] = topic
    if "max_iterations" in params or accepts_var_kw:
        kwargs["max_iterations"] = max_iterations
    if "max_seeds" in params or accepts_var_kw:
        kwargs["max_seeds"] = 1
    if "single_seed" in params or accepts_var_kw:
        kwargs["single_seed"] = True

    return fn(config, **kwargs)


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
    overrides: dict[str, object] = {
        "base.paths.runs_dir": str(args.runs_dir),
        "evolution.budget": args.max_iterations,
        "evolution.max_iter_per_seed": args.max_iterations,
    }
    config = load_experiment_config(args.config, overrides=overrides)
    try:
        invoke_single_seed_demo(
            config,
            exp_id=args.exp_id,
            topic=args.topic,
            max_iterations=args.max_iterations,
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
