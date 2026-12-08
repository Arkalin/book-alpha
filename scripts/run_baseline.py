"""Write the primary-universe Alpha158 Train/Valid baseline before opening the holdout."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from bookalpha.backtest.runner import run_alpha158_baseline
from bookalpha.config import load_experiment_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ablations/full.yaml")
    parser.add_argument("--exp-id", default="alpha158")
    args = parser.parse_args(argv)
    try:
        if Path(args.exp_id).name != args.exp_id or args.exp_id in {"", ".", ".."}:
            raise ValueError("exp-id must be one directory name")
        cfg = load_experiment_config(args.config)
        universe = cfg.base.universe.primary
        directory = Path(cfg.base.paths.runs_dir) / args.exp_id / "backtest"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{universe}_alpha158_baseline.json"
        if target.exists():
            raise FileExistsError(f"Report already exists: {target}")
        summary = run_alpha158_baseline(cfg, exp_id=args.exp_id, universe=universe)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            ready = Path(temporary) / target.name
            ready.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
            os.link(ready, target)  # Publish the complete report without replacing an existing run.
    except (ImportError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
