"""M2 regression tests. Model responses are deterministic and never use the network."""

import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from bookalpha.config import load_rag_config
from bookalpha.rag import (
    build_dual_library_indexes,
    get_chapter_context,
    ingest,
    parsing,
    providers,
    search_alpha_ideas,
    search_remediation,
)
from bookalpha.rag.index import RUN_INDEX_VERSION_FILE, IndexLayout, load_run_index_version
from bookalpha.rag.parsing import passages
from bookalpha.rag.retriever import HybridRetriever
from bookalpha.schemas import LibraryType

ROOT = Path(__file__).resolve().parents[2]


def test_structural_chunks_preserve_math_tables_pages_and_overlap():
    cfg = load_rag_config(ROOT / "configs/rag.yaml").chunking
    cfg.target_min_tokens, cfg.target_max_tokens, cfg.overlap_tokens = 4, 6, 2
    table = "| A | B |\n|---|---|\n| x | y |"
    formula = "$$\nx + y\n\n= z + w\n$$"
    md = (
        f"# Book\n## Signal\n<!-- page: 7 -->\none two three four five six seven eight\n\n{formula}"
    )
    md += f"\n\n<!-- page: 8 -->\n### Costs\n{table}"
    chunks = list(passages(md, cfg))
    assert chunks == [
        ("Book / Signal", 7, "one two three four five six"),
        ("Book / Signal", 7, "five six seven eight"),
        ("Book / Signal", 7, formula),
        ("Book / Signal / Costs", 8, table),
    ]


def test_fallback_parser_preserves_mineru_provenance(tmp_path, monkeypatch):
    # Stand in for the optional CLI and exercise its page-indexed output format.
    def run(args, check):
        assert args[:2] == ["mineru", "-p"] and check
        Path(args[-1], "book_content_list.json").write_text(
            json.dumps(
                [
                    {"page_idx": 3, "type": "text", "text_level": 1, "text": "Pressure"},
                    {"page_idx": 3, "type": "equation", "text": "x+y"},
                    {"page_idx": 4, "type": "table", "table_body": "<table>cells</table>"},
                ]
            )
        )

    monkeypatch.setattr(parsing.subprocess, "run", run)
    cfg = load_rag_config(ROOT / "configs/rag.yaml")
    cfg.parser.backend = "unavailable"
    text = ingest._read_pdf(tmp_path / "book.pdf", cfg)
    assert "<!-- page: 4 -->\n\n# Pressure\n\n$$\nx+y\n$$" in text
    assert "<!-- page: 5 -->\n\n<table>cells</table>" in text


def fake_post(endpoint, route, payload, timeout, retries):
    if route == "embeddings":
        return {
            "data": [
                {"index": i, "embedding": [i + 1, 1]}
                for i in reversed(range(len(payload["input"])))
            ]
        }
    if route == "rerank":
        return {
            "results": [
                {"index": i, "relevance_score": 0.9 if "direct" in doc else 0.8}
                for i, doc in enumerate(payload["documents"])
            ][::-1]
        }
    assert route == "chat/completions"
    source = json.loads(payload["messages"][1]["content"])
    chapter = source["chapter"]
    transfer = chapter.split()[0]
    remedy = source["library_type"] == "remediation"
    card = dict(
        transferability=transfer,
        factor_family="risk_control" if remedy else "reversal",
        required_fields=["close"],
        unimplementable_fields=["depth"] if transfer == "proxyable" else [],
        proxy_hints=["Use daily turnover"] if transfer == "proxyable" else [],
        decay_symptoms=["COST_EROSION"] if remedy else [],
        is_formula_list="list" in chapter,
        has_formula=True,
        mechanism_summary="Temporary pressure dissipates.",
        applicable_regimes=[],
        failure_modes=[],
    )
    return {"choices": [{"message": {"content": json.dumps(card)}}]}


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    cfg = load_rag_config(ROOT / "configs/rag.yaml")
    for lib in LibraryType:
        raw = tmp_path / lib.value
        raw.mkdir()
        setattr(cfg.libraries, f"{lib.value}_raw_dir", str(raw))
        setattr(cfg.libraries, f"{lib.value}_index_dir", str(tmp_path / "indexes" / lib.value))
    cfg_path = tmp_path / "rag.yaml"
    cfg_path.write_text(yaml.safe_dump({"rag": cfg.model_dump()}))
    monkeypatch.setenv("BOOKALPHA_RAG_CONFIG", str(cfg_path))
    monkeypatch.setenv("BOOKALPHA_LLM_CONFIG", str(ROOT / "configs/llm.yaml"))
    monkeypatch.setattr(providers, "_post", fake_post)
    return cfg


def test_public_cli_build_and_react_search(corpus, monkeypatch):
    pytest.importorskip("faiss")
    pytest.importorskip("rank_bm25")
    pytest.importorskip("jieba")
    from scripts.ingest_books import main

    cfg = corpus
    chapters = [
        "direct A",
        "direct B",
        "direct C",
        "direct list",
        "proxyable D",
        "proxyable E",
        "non_transferable F",
    ]
    idea = Path(cfg.libraries.alpha_idea_raw_dir) / "研究.md"
    idea.write_text(
        "\n\n".join(
            f"<!-- page: {i} -->\n# {c}\n压力消退。 $x_{i}$" for i, c in enumerate(chapters, 1)
        )
    )
    remedy = Path(cfg.libraries.remediation_raw_dir) / "Methods.md"
    remedy.write_text("# direct scaling\nCosts erode returns.")
    assert main(["--config", str(idea.parents[1] / "rag.yaml")]) == 0

    results = search_alpha_ideas("压力")
    assert Counter(x.transferability for x in results) == {"direct": 3, "proxyable": 2}
    assert all(x.text is None and x.is_card and x.citation for x in results)
    assert "direct list" not in {x.chapter for x in results}
    raw = search_alpha_ideas("压力", "reversal", ["direct A"], "raw_chunk", False, 10)
    assert {x.chapter for x in raw} == {"direct B", "direct C", "direct list"}
    assert raw[-1].score == pytest.approx(0.9 * cfg.retrieval.formula_list_downweight)
    for hit in raw:
        assert hit.text and f"$x_{hit.page}$" in hit.text
        ctx = get_chapter_context(hit.chunk_id, window=99)
        assert ctx.center_chunk.text == hit.text and not ctx.previous_chunks and not ctx.next_chunks
        assert (
            get_chapter_context(hit.chunk_id, 0, False).center_chunk.text == hit.mechanism_summary
        )
    assert search_alpha_ideas("压力", "liquidity") == []
    assert not search_remediation(["SIGN_FLIP"], "cost")
    (fix,) = search_remediation(["COST_EROSION"], "")
    assert get_chapter_context(fix.chunk_id).book == remedy.name
    with pytest.raises(KeyError):
        get_chapter_context("unknown")

    old_version = IndexLayout(cfg).published_version()
    assert old_version is not None
    pinned = HybridRetriever(cfg, index_version=old_version)

    # Failed rebuilds must leave both previous archives queryable.
    idea.write_text("# direct replacement\nNew source.")

    def unavailable(*args):
        raise RuntimeError("tagger offline")

    with monkeypatch.context() as patch:
        patch.setattr(providers, "annotate", unavailable)
        with pytest.raises(RuntimeError, match="tagger offline"):
            build_dual_library_indexes(cfg)
    assert [x.chunk_id for x in search_alpha_ideas("压力")] == [x.chunk_id for x in results]
    remedy.unlink()
    build_dual_library_indexes(cfg)
    assert [x.chapter for x in search_alpha_ideas("压力")] == ["direct replacement"]
    assert search_remediation([], "cost") == []
    with pytest.raises(KeyError):
        get_chapter_context(results[0].chunk_id)
    assert pinned.search_alpha_ideas("压力") == results
    assert pinned.get_context(results[0].chunk_id).center_chunk.text
    assert pinned.get_context(fix.chunk_id).chapter == fix.chapter


@pytest.mark.parametrize(
    "payload",
    ["{", "null", '{"version": 42}', '{"version": "../archive"}', '{"unexpected": true}'],
)
def test_invalid_run_rag_version_is_not_treated_as_a_legacy_run(tmp_path, payload):
    (tmp_path / RUN_INDEX_VERSION_FILE).write_text(payload, encoding="ascii")
    with pytest.raises(ValueError, match="Invalid index version"):
        load_run_index_version(tmp_path)


@pytest.mark.parametrize("route", ["embeddings", "rerank"])
def test_reject_incomplete_model_responses(monkeypatch, route):
    monkeypatch.setattr(providers, "_post", lambda *args: {"data": [], "results": []})
    with pytest.raises(ValueError, match="cover"):
        if route == "embeddings":
            providers.embed(["one"], providers.settings().embedding)
        else:
            providers.rerank("query", ["one"], providers.settings().rerank)


def test_rank_fusion_uses_both_orders_and_filters_before_cutoff(monkeypatch):
    import numpy as np

    from bookalpha.rag.index import LibraryIndex

    # Document 2 is second in both channels. Neither winner appears in both top two.
    class Dense:
        d = 2

        def search(self, vectors, count):
            return None, np.array([[3, 0, 2, 1]])

    class Sparse:
        def get_scores(self, tokens):
            return [0.0, 0.9, 0.8, 1.0]

    monkeypatch.setattr(providers, "embed", lambda texts, cfg: np.array([[0.0, 1.0]]))
    monkeypatch.setattr("bookalpha.rag.index.tokenize", str.split)
    db = LibraryIndex.__new__(LibraryIndex)
    db.model = providers.settings().embedding.model
    db.chunks, db.dense, db.sparse = [None] * 4, Dense(), Sparse()
    assert db.candidates(
        "signal", {0, 1, 2}, k=2, rrf=60, embedding=providers.settings().embedding
    ) == [2, 0]


def test_context_window_and_redaction_apply_to_neighbors(monkeypatch):
    from types import SimpleNamespace

    from bookalpha.rag import HybridRetriever
    from bookalpha.testing.rag import chunks

    base = chunks()[0]
    rows = [
        base.model_copy(update={"chunk_id": str(i), "chapter": chapter, "page": i + 1})
        for i, chapter in enumerate(["First", "Second", "Second", "Second", "Third"])
    ]
    db = SimpleNamespace(chunks=rows, positions={row.chunk_id: i for i, row in enumerate(rows)})
    retriever = HybridRetriever(load_rag_config(ROOT / "configs/rag.yaml"))
    monkeypatch.setattr(retriever, "_library", lambda lib: db)
    ctx = retriever.get_context("2", window=3, include_raw_formula=False)
    assert [r.chunk_id for r in ctx.previous_chunks] == ["1"]
    assert [r.chunk_id for r in ctx.next_chunks] == ["3"]
    assert all(
        r.text == base.mechanism_summary
        for r in [*ctx.previous_chunks, ctx.center_chunk, *ctx.next_chunks]
    )
    assert retriever.get_context("2", window=0).center_chunk.text == base.text


def test_interleaved_experiments_use_their_own_libraries_and_models(corpus, tmp_path, monkeypatch):
    from bookalpha.config import load_experiment_config
    from bookalpha.rag import HybridRetriever

    pytest.importorskip("faiss")
    pytest.importorskip("rank_bm25")
    pytest.importorskip("jieba")
    # An accidental fallback to either standalone settings file must fail.
    for env in ("BOOKALPHA_LLM_CONFIG", "BOOKALPHA_RAG_CONFIG"):
        monkeypatch.setenv(env, str(tmp_path / "missing.yaml"))
    calls = []

    def record(endpoint, route, payload, timeout, retries):
        calls.append((route, payload["model"], endpoint.base_url_env, timeout))
        return fake_post(endpoint, route, payload, timeout, retries)

    monkeypatch.setattr(providers, "_post", record)
    services = {}
    for name, weight in [("A", 0.25), ("B", 0.75)]:
        overrides = {"rag.retrieval.formula_list_downweight": weight}
        for lib in LibraryType:
            raw = Path(getattr(corpus.libraries, f"{lib.value}_raw_dir"))
            (raw / "common.md").write_text(f"# direct list\n{name} {lib.value} source")
            overrides[f"rag.libraries.{lib.value}_raw_dir"] = str(raw)
            overrides[f"rag.libraries.{lib.value}_index_dir"] = str(tmp_path / name / lib.value)
        for role in ("embedding", "rerank"):
            overrides[f"llm.{role}.model"] = f"{name}-{role}"
            overrides[f"llm.{role}.base_url_env"] = f"{name}_{role.upper()}_URL"
            overrides[f"llm.{role}.timeout_seconds"] = 17
        cfg = load_experiment_config(ROOT / "configs/ablations/full.yaml", overrides)
        build_dual_library_indexes(cfg.rag, llm=cfg.llm)
        services[name] = HybridRetriever(cfg.rag, cfg.llm)

    for name, other, weight in [("B", "A", 0.75), ("A", "B", 0.25), ("B", "A", 0.75)]:
        service = services[name]
        calls.clear()
        (idea,) = service.search_alpha_ideas("pressure")
        (remedy,) = service.search_remediation(["COST_EROSION"], "cost")
        assert (
            calls
            == [
                ("embeddings", f"{name}-embedding", f"{name}_EMBEDDING_URL", 17),
                ("rerank", f"{name}-rerank", f"{name}_RERANK_URL", 17),
            ]
            * 2
        )
        for hit in (idea, remedy):
            assert hit.score == pytest.approx(0.9 * weight)
            assert service.get_chapter_context(hit.chunk_id).center_chunk.text == (
                f"{name} {hit.library_type.value} source"
            )
            with pytest.raises(KeyError):
                services[other].get_chapter_context(hit.chunk_id)


@pytest.mark.parametrize("legacy", [False, True], ids=["versioned", "legacy"])
def test_publication_failure_keeps_both_old_libraries_searchable(corpus, monkeypatch, legacy):
    from shutil import copyfile

    from bookalpha.rag.index import IndexLayout

    pytest.importorskip("faiss")
    pytest.importorskip("rank_bm25")
    pytest.importorskip("jieba")
    layout = IndexLayout(corpus)

    def write_sources(version):
        for lib in LibraryType:
            raw = Path(getattr(corpus.libraries, f"{lib.value}_raw_dir"))
            (raw / "same.md").write_text(f"# direct {version}\n{version} {lib.value} source")

    def check_visible(version):
        (idea,) = search_alpha_ideas("pressure")
        (remedy,) = search_remediation(["COST_EROSION"], "cost")
        for lib, hit in [(LibraryType.ALPHA_IDEA, idea), (LibraryType.REMEDIATION, remedy)]:
            assert hit.chapter == f"direct {version}"
            assert get_chapter_context(hit.chunk_id).center_chunk.text == (
                f"{version} {lib.value} source"
            )

    write_sources("old")
    previous = build_dual_library_indexes(corpus)
    if legacy:
        for lib, directory in layout.directories.items():
            copyfile(previous[lib.value], directory / "hybrid.zip")
        layout.pointer.unlink()
    old_paths = layout.published()
    check_visible("old")
    write_sources("new")
    attempted = {}

    def fail_switch(src, dst):
        assert dst == layout.pointer
        attempted.update(layout.archives(Path(src).read_text()))
        assert all(path.is_file() for path in attempted.values())
        assert layout.published() == old_paths
        check_visible("old")
        raise OSError("version switch failed")

    with monkeypatch.context() as patch:
        patch.setattr(ingest.os, "replace", fail_switch)
        with pytest.raises(OSError, match="version switch failed"):
            build_dual_library_indexes(corpus)
    assert attempted and all(not path.exists() for path in attempted.values())
    assert layout.published() == old_paths
    check_visible("old")

    build_dual_library_indexes(corpus)
    check_visible("new")
    assert all(path.exists() for path in old_paths.values())
