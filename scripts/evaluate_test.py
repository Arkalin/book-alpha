#!/usr/bin/env python3
"""Evaluate frozen experiments on the held-out test set."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from bookalpha.schemas import RunManifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=str, default="runs", help="Experiment runs directory")
    parser.add_argument("--exp-id", help="Evaluate one completed experiment in runs-dir")
    parser.add_argument(
        "--universes", nargs="+", default=["csi300", "csi500"], help="Stock universes to evaluate"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.runs_dir)
    try:
        from bookalpha.backtest.evaluation import evaluate_run

        if args.exp_id:
            if Path(args.exp_id).name != args.exp_id or args.exp_id in {".", ".."}:
                raise ValueError("exp-id must be one directory name")
            runs = [root / args.exp_id]
        else:
            runs = []
            for item in sorted(root.glob("*/manifest.json")):
                manifest = RunManifest.model_validate_json(item.read_bytes())
                if not manifest.is_mock and manifest.status == "completed":
                    runs.append(item.parent)
        if not runs:
            raise ValueError(f"No completed real experiments in {root}")
        for run in runs:
            count = evaluate_run(run, args.universes)
            print(f"{run.name}: {count} reports in {run / 'backtest'}")
    except (ImportError, NotImplementedError, ValueError, OSError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
