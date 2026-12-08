#!/usr/bin/env python3
"""Run one factor evolution experiment."""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import uuid4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=str, default="configs/ablations/full.yaml", help="Experiment config"
    )
    parser.add_argument("--budget", type=int, default=None, help="Override the evaluation budget")
    parser.add_argument("--exp-id", type=str, default=None, help="Experiment identifier")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run")
    return parser


def _generate_exp_id(ablation_name: str) -> str:
    safe_ablation = re.sub(r"[^A-Za-z0-9_-]+", "_", ablation_name)[:64].strip("_-") or "run"
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return f"{safe_ablation}_{timestamp}_{uuid4().hex[:12]}"


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)

        import dotenv

        dotenv.load_dotenv(override=False)
        if args.resume and not (args.exp_id and args.exp_id.strip()):
            print("Error: --exp-id is required when --resume is set.", file=sys.stderr)
            return 2
        budget: int | None = args.budget
        if budget is not None and budget <= 0:
            print("Error: --budget must be a positive integer.", file=sys.stderr)
            return 2

        from bookalpha.config import load_experiment_config

        overrides = {"evolution.budget": budget} if budget is not None else None
        config = load_experiment_config(args.config, overrides)
        if config.llm.provider.protocol == "codex_oauth":
            from bookalpha.utils.codex import open_app_server

            # Guide a new user to login before opening a run or loading research data.
            deadline = time.monotonic() + 10
            with open_app_server(deadline) as server:
                server.require_chatgpt(deadline)
        exp_id: str | None = args.exp_id
        if exp_id is None:
            exp_id = _generate_exp_id(config.evolution.ablation_name)

        from bookalpha.agents.graph import run_evolution_loop
        from bookalpha.utils.logging import configure_logging

        configure_logging(level="INFO", log_file=None)
        run_dir = run_evolution_loop(config, exp_id=exp_id, resume=args.resume)
        print(run_dir)
        return 0
    except KeyboardInterrupt:
        print("Evolution run interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Error running evolution: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
