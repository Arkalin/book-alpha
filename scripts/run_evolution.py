#!/usr/bin/env python3
"""Run one factor evolution experiment."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=str, default="configs/ablations/full.yaml", help="Experiment config"
    )
    parser.add_argument("--budget", type=int, default=None, help="Override the evaluation budget")
    parser.add_argument("--exp-id", type=str, default=None, help="Experiment identifier")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print("run_evolution.py is not yet implemented (planned for M4).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
