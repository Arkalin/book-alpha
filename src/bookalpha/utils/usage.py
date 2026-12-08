"""Record and persist per-role LLM usage."""

from __future__ import annotations

import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from bookalpha.schemas import RoleUsage, UsageSummary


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
    """Record one request and recalculate the totals from all roles."""
    if not isinstance(role, str) or not role:
        raise ValueError("role must be a non-empty string")
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a non-empty string")
    for name, count in (
        ("input_tokens", input_tokens),
        ("output_tokens", output_tokens),
        ("retries", retries),
    ):
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if not math.isfinite(estimated_cost_usd) or estimated_cost_usd < 0.0:
        raise ValueError("estimated_cost_usd must be finite and non-negative")

    usage = summary.roles.get(role)
    if usage is None:
        usage = RoleUsage(role=role, model=model)
        summary.roles[role] = usage

    usage.model = model
    usage.requests += 1
    usage.retries += retries
    usage.input_tokens += input_tokens
    usage.output_tokens += output_tokens
    usage.estimated_cost_usd += estimated_cost_usd

    roles = summary.roles.values()
    summary.total_requests = sum(usage.requests for usage in roles)
    summary.total_retries = sum(usage.retries for usage in roles)
    summary.total_input_tokens = sum(usage.input_tokens for usage in roles)
    summary.total_output_tokens = sum(usage.output_tokens for usage in roles)
    summary.total_estimated_cost_usd = sum((usage.estimated_cost_usd for usage in roles), 0.0)
    return summary


def save_usage_summary(summary: UsageSummary, path: str | Path) -> Path:
    """Atomically write a usage summary as UTF-8 JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=destination.parent, delete=False
    )
    try:
        with temporary_file:
            temporary_file.write(summary.model_dump_json(indent=2) + "\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_file.name, destination)
    except BaseException:
        Path(temporary_file.name).unlink(missing_ok=True)
        raise
    return destination


def load_usage_summary(path: str | Path) -> UsageSummary:
    """Load and validate a saved usage summary for resuming a run."""
    return UsageSummary.model_validate_json(Path(path).read_text(encoding="utf-8"))
