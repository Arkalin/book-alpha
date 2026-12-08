"""Injectable services for the evolution runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol
from zipfile import is_zipfile

from bookalpha.schemas import SplitMode

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import pandas as pd

    from bookalpha.config import (
        BaseConfig,
        EvolutionConfig,
        ExperimentConfig,
        LLMConfig,
        RetrievalConfig,
    )
    from bookalpha.schemas import ChapterContext, LibraryType, RetrievalResult, SandboxReport
    from bookalpha.utils.llm import RoleLLMClient, UsageCallback


class _DataLoader(Protocol):
    def __call__(
        self,
        config: BaseConfig,
        *,
        universe: str | None = None,
        mode: SplitMode = SplitMode.EVOLUTION,
    ) -> pd.DataFrame: ...


class _ForwardReturns(Protocol):
    def __call__(
        self,
        config: BaseConfig,
        *,
        mode: SplitMode,
        horizons: Sequence[int],
        market: pd.DataFrame,
    ) -> dict[int, pd.Series]: ...


class _IdeaSearch(Protocol):
    def __call__(
        self,
        query: str,
        factor_family: str | None = None,
        exclude_chapters: list[str] | None = None,
        view: Literal["mechanism_card", "raw_chunk"] = "mechanism_card",
        include_proxyable: bool = True,
        top_k: int = 5,
    ) -> list[RetrievalResult]: ...


class _RemediationSearch(Protocol):
    def __call__(
        self, symptoms: list[str], query: str, top_k: int = 5
    ) -> list[RetrievalResult]: ...


class _ChapterContextLookup(Protocol):
    def __call__(
        self, chunk_id: str, window: int = 1, include_raw_formula: bool = True
    ) -> ChapterContext: ...


class _SandboxExecutor(Protocol):
    def __call__(
        self,
        code: str,
        df: pd.DataFrame,
        *,
        config: EvolutionConfig | None = None,
        parent_code: str | None = None,
    ) -> tuple[pd.Series | None, SandboxReport]: ...


class _EvaluatorFactory(Protocol):
    def __call__(
        self, config: ExperimentConfig, *, mode: SplitMode = SplitMode.EVOLUTION
    ) -> Any: ...


class _LLMClientFactory(Protocol):
    def __call__(
        self, config: LLMConfig, *, role: str, on_usage: UsageCallback | None = None
    ) -> RoleLLMClient: ...


def _default_load_market_data(
    config: BaseConfig, *, universe: str | None = None, mode: SplitMode = SplitMode.EVOLUTION
) -> pd.DataFrame:
    from bookalpha.data import loader

    return loader.load_market_data(config, universe=universe, mode=mode)


def _default_load_alpha158(
    config: BaseConfig, *, universe: str | None = None, mode: SplitMode = SplitMode.EVOLUTION
) -> pd.DataFrame:
    from bookalpha.data import loader

    return loader.load_alpha158(config, universe=universe, mode=mode)


def _default_load_forward_returns(
    config: BaseConfig,
    *,
    mode: SplitMode,
    horizons: Sequence[int],
    market: pd.DataFrame,
) -> dict[int, pd.Series]:
    from bookalpha.data import loader

    return loader.load_forward_returns(config, mode=mode, horizons=horizons, market=market)


def _default_diagnostic_context(config: BaseConfig, market: pd.DataFrame) -> pd.DataFrame:
    from bookalpha.data import loader

    return loader.load_diagnostic_context(config, market)


def _default_search_alpha_ideas(
    query: str,
    factor_family: str | None = None,
    exclude_chapters: list[str] | None = None,
    view: Literal["mechanism_card", "raw_chunk"] = "mechanism_card",
    include_proxyable: bool = True,
    top_k: int = 5,
) -> list[RetrievalResult]:
    from bookalpha.rag import tools

    return tools.search_alpha_ideas(
        query,
        factor_family=factor_family,
        exclude_chapters=exclude_chapters,
        view=view,
        include_proxyable=include_proxyable,
        top_k=top_k,
    )


def _default_search_remediation(
    symptoms: list[str], query: str, top_k: int = 5
) -> list[RetrievalResult]:
    from bookalpha.rag import tools

    return tools.search_remediation(symptoms, query, top_k=top_k)


def _default_get_chapter_context(
    chunk_id: str, window: int = 1, include_raw_formula: bool = True
) -> ChapterContext:
    from bookalpha.rag import tools

    return tools.get_chapter_context(
        chunk_id, window=window, include_raw_formula=include_raw_formula
    )


def _default_execute_factor_in_sandbox(
    code: str,
    df: pd.DataFrame,
    *,
    config: EvolutionConfig | None = None,
    parent_code: str | None = None,
) -> tuple[pd.Series | None, SandboxReport]:
    from bookalpha.sandbox import runner

    return runner.execute_factor_in_sandbox(code, df, config=config, parent_code=parent_code)


def _default_evaluator_factory(
    config: ExperimentConfig, *, mode: SplitMode = SplitMode.EVOLUTION
) -> Any:
    from bookalpha.diagnostics import engine

    return engine.FactorEvaluator(config, mode=mode)


def _default_llm_client_factory(
    config: LLMConfig, *, role: str, on_usage: UsageCallback | None = None
) -> RoleLLMClient:
    from bookalpha.utils import llm

    return llm.create_llm_client(config, role=role, on_usage=on_usage)


@dataclass
class EvolutionServices:
    """Resolve the production services at call time unless explicitly overridden."""

    load_market_data: _DataLoader = _default_load_market_data
    load_alpha158: _DataLoader = _default_load_alpha158
    load_forward_returns: _ForwardReturns = _default_load_forward_returns
    search_alpha_ideas: _IdeaSearch = _default_search_alpha_ideas
    search_remediation: _RemediationSearch = _default_search_remediation
    get_chapter_context: _ChapterContextLookup = _default_get_chapter_context
    execute_factor_in_sandbox: _SandboxExecutor = _default_execute_factor_in_sandbox
    evaluator_factory: _EvaluatorFactory = _default_evaluator_factory
    llm_client_factory: _LLMClientFactory = _default_llm_client_factory
    retrieval: RetrievalConfig | None = None
    load_diagnostic_context: Callable[[BaseConfig, pd.DataFrame], pd.DataFrame] | None = None
    chunk_libraries: Callable[[], dict[str, LibraryType]] | None = None


def default_evolution_services(
    config: ExperimentConfig | None = None, *, index_version: str | None = None
) -> EvolutionServices:
    if config is None or not (
        config.evolution.use_idea_rag or config.evolution.use_remediation_rag
    ):
        return EvolutionServices(load_diagnostic_context=_default_diagnostic_context)

    from bookalpha.rag.retriever import HybridRetriever

    tools = HybridRetriever(config.rag, config.llm, index_version=index_version)
    return EvolutionServices(
        search_alpha_ideas=tools.search_alpha_ideas,
        search_remediation=tools.search_remediation,
        get_chapter_context=tools.get_chapter_context,
        retrieval=config.rag.retrieval,
        load_diagnostic_context=_default_diagnostic_context,
        chunk_libraries=tools.chunk_libraries
        if index_version
        and all(is_zipfile(path) for path in tools.layout.archives(index_version).values())
        else None,
    )
