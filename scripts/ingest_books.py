#!/usr/bin/env python3
"""Build the dual-library RAG indexes from EPUB, PDF, or Markdown sources."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=str, default="configs/rag.yaml", help="Dual-library RAG config"
    )
    parser.add_argument("--build-plan", help="Optional manifest and QA gates for a planned release")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from bookalpha.config import load_rag_config
    from bookalpha.rag import build_dual_library_indexes

    args = build_parser().parse_args(argv)
    config = load_rag_config(args.config)
    if args.build_plan:
        from bookalpha.rag.build_plan import load_build_plan

        paths = build_dual_library_indexes(config, build_plan=load_build_plan(args.build_plan))
    else:
        paths = build_dual_library_indexes(config)
    for library, path in paths.items():
        print(f"{library}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
