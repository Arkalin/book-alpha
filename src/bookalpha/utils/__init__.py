"""Shared utility interfaces for LLM clients, usage, logging, and code diffs."""

from __future__ import annotations

from .diff import compute_code_diff
from .llm import create_llm_client
from .logging import configure_logging
from .usage import record_role_usage, save_usage_summary

__all__ = [
    "compute_code_diff",
    "configure_logging",
    "create_llm_client",
    "record_role_usage",
    "save_usage_summary",
]
