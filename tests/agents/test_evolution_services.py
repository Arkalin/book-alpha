"""Exercise evolution service bindings with synthetic quotes and retrieval probes."""

from pathlib import Path
from typing import Any

import pytest

from bookalpha.agents.roles import build_researcher_tools
from bookalpha.agents.services import default_evolution_services
from bookalpha.config import load_experiment_config
from bookalpha.data import loader
from bookalpha.rag import providers
from bookalpha.rag.retriever import HybridRetriever
from bookalpha.schemas import ChapterContext, LibraryType, RetrievalResult, SplitMode
from bookalpha.testing import market, rag


def test_labels_use_post_exit_quotes_but_never_cross_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_experiment_config("configs/ablations/full.yaml")
    quotes = market.load_market_data(config.base)
    symbol = quotes.index[0][1]
    dates = quotes.loc[(slice(None), symbol), :].index.get_level_values("datetime")
    # Drop membership at the exit open; the instrument still trades.
    panel = quotes.drop(index=(dates[2], symbol))
    monkeypatch.setattr(loader, "load_forward_returns", market.load_forward_returns)
    services = default_evolution_services(config)
    labels = services.load_forward_returns(
        config.base, market=panel, horizons=[1], mode=SplitMode.EVOLUTION
    )[1]

    assert labels.index.equals(panel.index)
    expected = quotes.loc[(dates[2], symbol), "open"] / quotes.loc[(dates[1], symbol), "open"] - 1
    assert labels.loc[(dates[0], symbol)] == pytest.approx(expected)
    for split in (SplitMode.TRAIN, SplitMode.VALID):
        split_dates = market.load_market_data(config.base, mode=split).index.unique("datetime")
        assert labels.loc[split_dates[-2:]].isna().all()


def test_search_and_chapter_lookup_stay_bound_to_their_experiment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first = load_experiment_config("configs/ablations/full.yaml")
    second = first.model_copy(deep=True)
    for config, name in [(first, "first"), (second, "second")]:
        config.rag.libraries.alpha_idea_index_dir = str(tmp_path / name / "ideas")
        config.rag.libraries.remediation_index_dir = str(tmp_path / name / "remedies")
        config.llm.embedding.model = f"embed-{name}"
        config.llm.rerank.model = f"rerank-{name}"
    first.rag.retrieval.default_view = "raw_chunk"
    first.rag.retrieval.include_proxyable = False
    first.rag.retrieval.top_k = 3
    first.rag.retrieval.direct_quota = 1
    services = default_evolution_services(first)
    other = default_evolution_services(second)

    def search(
        self: HybridRetriever, query: str, *, library_type: LibraryType, **options: Any
    ) -> list[RetrievalResult]:
        assert self.config is expected.rag
        assert providers.settings() is expected.llm
        assert options["top_k"] == expected.rag.retrieval.top_k
        if library_type == LibraryType.ALPHA_IDEA:
            assert options["view"] == expected.rag.retrieval.default_view
            assert options["include_proxyable"] == expected.rag.retrieval.include_proxyable
        else:
            assert options["symptoms"] == ["HIGH_REDUNDANCY"]
        return []

    def lookup(self: HybridRetriever, chunk_id: str, **options: Any) -> ChapterContext:
        assert self.config is expected.rag
        assert providers.settings() is expected.llm
        return rag.get_chapter_context(chunk_id, **options)

    monkeypatch.setattr(HybridRetriever, "search", search)
    monkeypatch.setattr(HybridRetriever, "get_context", lookup)
    outer = first.llm.model_copy(deep=True)
    with providers.use_llm_config(outer):
        for expected, bound in [(first, services), (second, other), (first, services)]:
            ideas, remediation = build_researcher_tools(expected.evolution, bound)
            assert (
                ideas.parameters["properties"]["top_k"]["default"] == expected.rag.retrieval.top_k
            )
            ideas.handler({"query": "pressure"})
            remediation.handler({"query": "scale", "symptoms": ["HIGH_REDUNDANCY"]})
            assert bound.get_chapter_context("idea-1").chunk_id == "idea-1"
            with pytest.raises(KeyError):
                bound.get_chapter_context("missing")
            assert providers.settings() is outer
