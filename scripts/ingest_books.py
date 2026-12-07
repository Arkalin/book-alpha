#!/usr/bin/env python3
"""Build the dual-library RAG indexes from books and papers."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=str, default="configs/rag.yaml", help="Dual-library RAG config"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print("ingest_books.py is not yet implemented (planned for M2).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
