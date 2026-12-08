"""Opt-in publication contracts using only synthetic books and model fixtures."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from bookalpha.config import load_llm_config, load_rag_config
from bookalpha.rag import build_dual_library_indexes, planned_build, providers
from bookalpha.rag.build_plan import BuildPlan, load_build_plan
from bookalpha.rag.index import IndexLayout, write_index
from bookalpha.rag.pdf import PhysicalPDF, sha256_file
from bookalpha.rag.retriever import HybridRetriever
from bookalpha.schemas import ChunkMetadata, FactorFamily, KnowledgeCard, LibraryType

pytest.importorskip("faiss")
pytest.importorskip("rank_bm25")
pytest.importorskip("jieba")


@pytest.fixture
def release(tmp_path, monkeypatch):
    config = load_rag_config("configs/rag.yaml")
    llm = load_llm_config("configs/llm.yaml")
    monkeypatch.setenv(llm.embedding.base_url_env, "http://127.0.0.1:18766/passage")
    for library in ("alpha_idea", "remediation"):
        for category in ("raw", "index"):
            folder = tmp_path / f"{library}-{category}"
            folder.mkdir()
            setattr(config.libraries, f"{library}_{category}_dir", str(folder))
    root = Path(config.libraries.alpha_idea_raw_dir)
    (root / "source.pdf").write_bytes(b"synthetic document, mock physical PDF extractor")
    monkeypatch.setattr(
        planned_build,
        "load_poppler",
        lambda _: PhysicalPDF(
            [
                "Past winners continue to outperform in equity markets.",
                "",
                "In these stock markets, past winners tend to continue to outperform.",
            ],
            {},
        ),
    )
    monkeypatch.setattr(
        providers, "embed", lambda texts, _: np.zeros((len(texts), 384), dtype="float32")
    )

    def disallow_annotation(*args):
        pytest.fail("Local build must not call the remote tagger")

    monkeypatch.setattr(providers, "annotate", disallow_annotation)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    metadata = {
        "raw_chunks": 19,
        "dense_vectors": 19,
        "bm25_documents": 19,
        "dense_dimension": 384,
        "models": {
            "embedding": llm.embedding.model,
            "rerank": llm.rerank.model,
            "sha256": {},
        },
        "sources": {"official": {"license": "synthetic", "permission": "test fixture"}},
        "entries": {},
    }
    for role in ("embedding", "rerank"):
        for asset in ("model.onnx", "tokenizer.json"):
            relpath = f"models/{role}/{asset}"
            path = bundle / relpath
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("test fixture checksums only")
            metadata["models"]["sha256"][relpath] = sha256_file(path)
    for key, name in (
        ("corpus_yaml_sha256", "corpus.yaml"),
        ("llm_yaml_sha256", "llm-local.yaml"),
        ("rag_yaml_sha256", "rag-local.yaml"),
    ):
        path = bundle / name
        path.write_text("{}")
        metadata[key] = sha256_file(path)
    records = []
    for i in range(19):
        id_ = f"certified-{i}"
        source = Path(config.libraries.remediation_raw_dir) / f"{id_}.md"
        source.write_text("Synthetic citation text.")
        fields = dict(
            chunk_id=id_,
            library_type=LibraryType.REMEDIATION,
            book="Certified test guidance",
            chapter="Methods",
            page=1,
            citation=f"Synthetic citation {i}",
            mechanism_summary="Independent check for higher coverage.",
            factor_family="risk_control",
            transferability="direct",
        )
        records.append((ChunkMetadata(**fields, text=source.read_text()), KnowledgeCard(**fields)))
        metadata["entries"][id_] = {
            "source": "official",
            "chunks": [{"chunk_id": id_}],
            "citation": fields["citation"],
            "raw_markdown_path": str(source),
            "raw_markdown_sha256": sha256_file(source),
        }
    archive = bundle / "hybrid.zip"
    write_index(archive, iter(records), llm)
    metadata["archive_sha256"] = sha256_file(archive)
    (bundle / "manifest.json").write_text(json.dumps(metadata))
    plan = {
        "schema_version": 1,
        "release": "preview",
        "alpha_annotation_mode": "local_rules_v1",
        "cache_dir": "cache",
        "expected_sources": [
            {
                "relpath": "source.pdf",
                "parser": "poppler",
                "language": "en-US",
                "sha256": sha256_file(root / "source.pdf"),
                "coverage_policy": {"expected_units": 3, "except_units": {2: "Blank leaf"}},
            },
        ],
        "remediation": {
            "mode": "certified_archive",
            "bundle_dir": "bundle",
            "expected_archive_sha256": metadata["archive_sha256"],
        },
    }
    plan_path = tmp_path / "plan.yaml"
    plan_path.write_text(yaml.safe_dump(plan))
    return config, llm, load_build_plan(plan_path), archive


def test_preview_copies_archive_byte_for_byte_and_does_not_publish(release, monkeypatch):
    config, llm, plan, archive = release
    paths = build_dual_library_indexes(config, llm=llm, build_plan=plan)
    assert paths["remediation"].read_bytes() == archive.read_bytes()
    assert IndexLayout(config).published_version() is None
    version = paths["alpha_idea"].parent.name
    manifest = json.loads(paths["alpha_idea"].with_name("manifest.json").read_bytes())
    assert manifest["alpha_sources"]["source.pdf"]["searchable_units"] == [1, 3]
    assert manifest["archives"]["remediation"]["count"] == 19
    retriever = HybridRetriever(config, llm, index_version=version)
    ids = retriever.chunk_libraries()
    assert list(ids.values()).count(LibraryType.ALPHA_IDEA) == 2
    assert ids["certified-0"] == LibraryType.REMEDIATION
    for idea in (key for key, value in ids.items() if value == LibraryType.ALPHA_IDEA):
        context = retriever.get_context(idea)
        assert not context.previous_chunks and not context.next_chunks
    monkeypatch.setattr(
        planned_build,
        "annotate_local",
        lambda *args, **kwargs: pytest.fail("Source/config already has reusable annotations"),
    )
    second = build_dual_library_indexes(config, llm=llm, build_plan=plan)
    repeated = json.loads(second["alpha_idea"].with_name("manifest.json").read_bytes())
    assert manifest["alpha_content_sha256"] == repeated["alpha_content_sha256"]


def test_bad_certificate_never_touches_existing_pointer_or_leaves_staging(release):
    config, llm, plan, archive = release
    archive.write_bytes(b"checksum mismatch")
    layout = IndexLayout(config)
    with pytest.raises(ValueError, match="Certified archive SHA-256"):
        build_dual_library_indexes(config, llm=llm, build_plan=plan)
    assert not layout.pointer.exists()
    for directory in layout.directories.values():
        assert not list((directory / "versions").iterdir())


def test_strict_requires_real_staging_acceptance_before_pointer_switch(release, monkeypatch):
    config, llm, plan, archive = release
    preview = build_dual_library_indexes(config, llm=llm, build_plan=plan)
    db = HybridRetriever(config, llm, index_version=preview["alpha_idea"].parent.name)
    idea_ids = [
        key for key, value in db.chunk_libraries().items() if value == LibraryType.ALPHA_IDEA
    ]
    manifest = json.loads(preview["alpha_idea"].with_name("manifest.json").read_bytes())
    review = archive.parent / "review.yaml"
    review.write_text(
        yaml.safe_dump(
            {
                "alpha_content_sha256": manifest["alpha_content_sha256"],
                "cards": [
                    {
                        "chunk_id": chunk_id,
                        "faithful": True,
                        "no_leak": True,
                        "location_correct": True,
                    }
                    for chunk_id in idea_ids
                ],
            }
        )
    )
    plan_values = plan.model_dump()
    plan_values.update(
        release="strict",
        acceptance={
            "query_model_config": "synthetic.yaml",
            "remediation_queries_sha256": "0" * 64,
            "reviewed_cards": str(review),
            "reviewed_cards_sha256": sha256_file(review),
            "alpha_queries": [
                {
                    "id": str(i),
                    "query": f"synthetic {i}",
                    "language": "en" if i % 2 else "zh",
                    "factor_family": list(FactorFamily)[i % 8].value,
                    "want_sources": ["source.pdf"],
                    "transferability": "direct" if i % 2 else "proxyable",
                    "slice": "formula" if i == 1 else "negation" if i == 2 else "topic",
                    "want_chunk_ids": idea_ids if i in {1, 2} else [],
                }
                for i in range(20)
            ],
        },
    )
    strict = BuildPlan.model_validate(plan_values)
    monkeypatch.setattr(planned_build, "_query_settings", lambda *args: llm)
    layout = IndexLayout(config)
    old = "a" * 32
    layout.pointer.write_text(old)
    must_fail = True

    def accept(config, llm, plan, qa, version, alpha, remediation, slugs):
        assert layout.published_version() == old
        pinned = HybridRetriever(config, llm, index_version=version)
        assert pinned.get_context(idea_ids[0]).center_chunk.library_type == LibraryType.ALPHA_IDEA
        assert len(alpha.chunks) == 2 and len(remediation.chunks) == len(slugs) == 19
        if must_fail:
            raise ValueError("Synthetic acceptance failure")
        return {"alpha_top5": 1.0}

    monkeypatch.setattr(planned_build, "_accept", accept)
    with pytest.raises(ValueError, match="Synthetic acceptance failure"):
        build_dual_library_indexes(config, llm=llm, build_plan=strict)
    assert layout.published_version() == old
    for path in preview.values():
        assert list(path.parent.parent.iterdir()) == [path.parent]
    must_fail = False
    published = build_dual_library_indexes(config, llm=llm, build_plan=strict)
    release_id = published["alpha_idea"].parent.name
    assert layout.published_version() == release_id
    assert layout.release_digest(release_id)
    published["remediation"].write_bytes(b"tampered release")
    with pytest.raises(ValueError, match="Pinned remediation archive SHA-256"):
        layout.release_digest(release_id)
