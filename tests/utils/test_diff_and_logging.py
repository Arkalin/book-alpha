"""Tests for unified code diffs and application logging."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest

from bookalpha.utils import compute_code_diff, configure_logging


@pytest.fixture
def bookalpha_logger(monkeypatch: pytest.MonkeyPatch) -> Iterator[logging.Logger]:
    logger = logging.getLogger("bookalpha")
    original_level, original_propagate = logger.level, logger.propagate
    monkeypatch.setattr(logger, "handlers", [])
    try:
        yield logger
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(original_level)
        logger.propagate = original_propagate


def test_identical_code_has_no_diff() -> None:
    code = "def compute_factor():\n    return 1\n"
    assert compute_code_diff(code, code) == ""


@pytest.mark.parametrize(
    ("file_options", "fromfile", "tofile"),
    [
        ({}, "parent.py", "candidate.py"),
        ({"fromfile": "old.py", "tofile": "new.py"}, "old.py", "new.py"),
    ],
)
def test_unified_diff(file_options: dict[str, str], fromfile: str, tofile: str) -> None:
    old_code = "def compute_factor():\n    return 1\n"
    new_code = "def compute_factor():\n    return 2\n"

    assert compute_code_diff(old_code, new_code, **file_options) == (
        f"--- {fromfile}\n"
        f"+++ {tofile}\n"
        "@@ -1,2 +1,2 @@\n"
        " def compute_factor():\n"
        "-    return 1\n"
        "+    return 2"
    )


@pytest.mark.parametrize(
    ("level", "expected_level"), [(" info ", logging.INFO), ("WARNING", logging.WARNING)]
)
def test_configure_logging_normalizes_level_and_filters_stderr(
    bookalpha_logger: logging.Logger,
    capsys: pytest.CaptureFixture[str],
    level: str,
    expected_level: int,
) -> None:
    configure_logging(level=level)

    assert bookalpha_logger.level == expected_level
    assert bookalpha_logger.handlers[0].level == expected_level
    assert bookalpha_logger.propagate is False
    bookalpha_logger.debug("below threshold")
    bookalpha_logger.log(expected_level, "at threshold")
    bookalpha_logger.error("above threshold")

    assert [line.split(" | ", 1)[1] for line in capsys.readouterr().err.splitlines()] == [
        f"{logging.getLevelName(expected_level)} | bookalpha | at threshold",
        "ERROR | bookalpha | above threshold",
    ]


def test_configure_logging_rejects_invalid_level(bookalpha_logger: logging.Logger) -> None:
    configure_logging()
    handlers = bookalpha_logger.handlers.copy()

    with pytest.raises(ValueError, match="Invalid log level: 'verbose'"):
        configure_logging(level="verbose")

    assert bookalpha_logger.level == logging.INFO
    assert bookalpha_logger.handlers == handlers


def test_configure_logging_creates_parent_directories_and_writes_utf8(
    bookalpha_logger: logging.Logger, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    log_file = tmp_path / "runs" / "experiment" / "run.log"
    configure_logging(level="error", log_file=str(log_file))

    bookalpha_logger.warning("below threshold")
    bookalpha_logger.error("因子")

    stderr = capsys.readouterr().err
    assert stderr.endswith(" | ERROR | bookalpha | 因子\n")
    assert "below threshold" not in stderr
    assert log_file.read_text(encoding="utf-8") == stderr


def test_configure_logging_replaces_and_closes_owned_handlers(
    bookalpha_logger: logging.Logger, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    log_file = tmp_path / "run.log"
    unrelated_handler = logging.NullHandler()
    bookalpha_logger.addHandler(unrelated_handler)
    configure_logging(log_file=log_file)
    _, old_console, old_file = bookalpha_logger.handlers
    assert isinstance(old_file, logging.FileHandler)
    old_stream = old_file.stream
    assert old_stream is not None

    with patch.object(old_console, "close", wraps=old_console.close) as close_console:
        configure_logging(log_file=log_file)

    close_console.assert_called_once_with()
    assert old_stream.closed
    assert old_file.stream is None
    assert old_console not in bookalpha_logger.handlers
    assert old_file not in bookalpha_logger.handlers
    assert unrelated_handler in bookalpha_logger.handlers
    bookalpha_logger.info("configured twice")

    stderr = capsys.readouterr().err
    assert len(stderr.splitlines()) == 1
    assert stderr.endswith(" | INFO | bookalpha | configured twice\n")
    assert log_file.read_text(encoding="utf-8") == stderr
