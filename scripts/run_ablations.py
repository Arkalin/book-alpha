#!/usr/bin/env python3
"""Run four equal-budget ablations or evaluate an explicitly frozen matrix."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import dotenv

from bookalpha.analysis.matrix import run_matrix


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, help="Override the common YAML budget")
    parser.add_argument("--configs-dir", type=Path, default=Path("configs/ablations"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument(
        "--evaluate-frozen",
        action="store_true",
        help="Hand the completed, frozen matrix to M1 for CSI300 and CSI500",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        dotenv.load_dotenv(override=False)
        run_matrix(args.configs_dir, args.runs_dir, args.budget, args.resume, args.evaluate_frozen)
        if args.evaluate_frozen:
            script = Path(__file__).with_name("evaluate_test.py")
            return subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--runs-dir",
                    str(args.runs_dir),
                    "--universes",
                    "csi300",
                    "csi500",
                ],
                check=False,
            ).returncode
    except (OSError, ValueError, NotImplementedError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
