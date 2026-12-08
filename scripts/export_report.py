#!/usr/bin/env python3
"""Export Markdown, LaTeX, CSV and presentation materials from completed runs."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from bookalpha.analysis.export import export


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--mock-only", action="store_true", help="Preview synthetic runs only")
    parser.add_argument("--figures", action="store_true", help="Render PNGs using the report extra")
    parser.add_argument("--pptx", action="store_true", help="Convert slides using Pandoc")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        export(
            args.runs_dir, args.out_dir, mock_only=args.mock_only, plot=args.figures, pptx=args.pptx
        )
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
