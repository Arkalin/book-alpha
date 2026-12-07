#!/usr/bin/env python3
"""Evaluate frozen experiments on the held-out test set."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=str, default="runs", help="Experiment runs directory")
    parser.add_argument(
        "--universes", nargs="+", default=["csi300", "csi500"], help="Stock universes to evaluate"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print("evaluate_test.py is not yet implemented (planned for M1).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
