#!/usr/bin/env python3
"""Export experiment results as report tables and figures."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=str, default="runs", help="Experiment runs directory")
    parser.add_argument("--out-dir", type=str, default="reports", help="Report output directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print("export_report.py is not yet implemented (planned for M6).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
