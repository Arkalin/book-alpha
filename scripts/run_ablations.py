#!/usr/bin/env python3
"""Run the ablation experiments with equal evaluation budgets."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=50, help="Evaluation budget per ablation")
    parser.add_argument(
        "--configs-dir", type=str, default="configs/ablations", help="Ablation config directory"
    )
    parser.add_argument("--runs-dir", type=str, default="runs", help="Experiment runs directory")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted runs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print("run_ablations.py is not yet implemented (planned for M6).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
