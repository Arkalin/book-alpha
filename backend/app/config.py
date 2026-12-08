"""Runtime settings for the BookAlpha FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CODEX_WEB_UNAVAILABLE = "Codex OAuth is available only in the local BookAlpha CLI."
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)


@dataclass(frozen=True)
class BackendSettings:
    """Configuration resolved from environment variables or explicit overrides."""

    runs_dir: Path
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    demo_timeout_seconds: float = 60.0
    default_replay_interval_ms: int = 400
    demo_config_path: Path = REPO_ROOT / "configs" / "ablations" / "full.yaml"

    @classmethod
    def from_env(cls, *, runs_dir: Path | None = None) -> BackendSettings:
        resolved_runs = (
            runs_dir.expanduser().resolve()
            if runs_dir is not None
            else Path(os.environ.get("BOOKALPHA_RUNS_DIR", str(REPO_ROOT / "runs")))
            .expanduser()
            .resolve()
        )
        raw_origins = os.environ.get("BOOKALPHA_CORS_ORIGINS")
        if raw_origins:
            origins = tuple(origin.strip() for origin in raw_origins.split(",") if origin.strip())
        else:
            origins = DEFAULT_CORS_ORIGINS

        timeout_raw = os.environ.get("BOOKALPHA_DEMO_TIMEOUT_SECONDS", "60")
        interval_raw = os.environ.get("BOOKALPHA_REPLAY_INTERVAL_MS", "400")
        config_raw = os.environ.get(
            "BOOKALPHA_DEMO_CONFIG",
            str(REPO_ROOT / "configs" / "ablations" / "full.yaml"),
        )

        return cls(
            runs_dir=resolved_runs,
            cors_origins=origins,
            demo_timeout_seconds=max(0.05, float(timeout_raw)),
            default_replay_interval_ms=max(0, int(interval_raw)),
            demo_config_path=Path(config_raw).expanduser().resolve(),
        )
