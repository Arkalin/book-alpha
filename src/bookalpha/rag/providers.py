"""Resolve retrieval provider settings without changing process-wide environment variables."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from bookalpha.config import LLMConfig, load_llm_config

_llm_config: ContextVar[LLMConfig | None] = ContextVar("rag_llm_config", default=None)


@contextmanager
def use_llm_config(config: LLMConfig) -> Iterator[None]:
    """Scope nested embedding and reranking calls to one experiment."""
    token = _llm_config.set(config)
    try:
        yield
    finally:
        _llm_config.reset(token)


def settings() -> LLMConfig:
    config = _llm_config.get()
    if config is not None:
        return config
    return load_llm_config(os.getenv("BOOKALPHA_LLM_CONFIG", "configs/llm.yaml"))
