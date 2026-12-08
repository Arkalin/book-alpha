"""Configure application logging."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from threading import Lock
from weakref import WeakSet

_configuration_lock = Lock()
_configured_handlers: WeakSet[logging.Handler] = WeakSet()


def configure_logging(*, level: str = "INFO", log_file: str | Path | None = None) -> None:
    """Send BookAlpha logs to stderr and optionally to a UTF-8 file."""
    log_level = logging.getLevelNamesMapping().get(level.strip().upper())
    if log_level is None:
        raise ValueError(f"Invalid log level: {level!r}")

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))

    logger = logging.getLogger("bookalpha")
    with _configuration_lock:
        for handler in logger.handlers[:]:
            if handler in _configured_handlers:
                logger.removeHandler(handler)
                handler.close()

        logger.setLevel(log_level)
        logger.propagate = False
        for handler in handlers:
            handler.setLevel(log_level)
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        _configured_handlers.update(handlers)
