"""Interfaces for recording and saving LLM usage."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from bookalpha.schemas import UsageSummary


def record_role_usage(
    summary: UsageSummary,
    *,
    role: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    retries: int = 0,
    estimated_cost_usd: float = 0.0,
) -> UsageSummary:
    raise NotImplementedError(
        "bookalpha.utils.usage.record_role_usage is not implemented yet (planned for M4)."
    )


def save_usage_summary(summary: UsageSummary, path: str | Path) -> Path:
    raise NotImplementedError(
        "bookalpha.utils.usage.save_usage_summary is not implemented yet (planned for M4)."
    )
