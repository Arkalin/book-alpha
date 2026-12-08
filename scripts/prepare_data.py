#!/usr/bin/env python3
"""Build isolated Qlib daily providers from local point-in-time observations."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from bookalpha.config import load_base_config
from bookalpha.data.prepare import build_providers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml", help="Base data configuration")
    parser.add_argument("--source-dir", type=Path, help="Directory with the three source CSVs")
    parser.add_argument(
        "--evolution-only", action="store_true", help="Publish only the Train/Valid provider"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        path = build_providers(
            load_base_config(args.config),
            source_dir=args.source_dir,
            include_test=not args.evolution_only,
        )
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Prepared Qlib data at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
