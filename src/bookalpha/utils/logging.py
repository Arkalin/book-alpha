"""Interface for configuring application logging."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def configure_logging(*, level: str = "INFO", log_file: str | Path | None = None) -> None:
    raise NotImplementedError(
        "bookalpha.utils.logging.configure_logging is not implemented yet (planned for M4)."
    )
