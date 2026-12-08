"""Opt-in publication contracts using only synthetic books and model fixtures."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from bookalpha.config import load_llm_config, load_rag_config
from bookalpha.rag import build_dual_library_indexes, planned_build, providers
from bookalpha.rag.build_plan import Acceptance, BuildPlan, load_build_plan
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


@pytest.mark.parametrize("mode", ["human_attestation", "independent_agent_audit"])
def test_strict_requires_real_staging_acceptance_before_pointer_switch(release, monkeypatch, mode):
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
    if mode == "independent_agent_audit":
        evidence = archive.parent / "evidence.yaml"
        evidence.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "review_mode": mode,
                    "reviewer_id": "synthetic-external-reviewer",
                    "reviewer_model": "synthetic-local-model",
                    "alpha_content_sha256": manifest["alpha_content_sha256"],
                    "reviewed_cards_sha256": sha256_file(review),
                }
            )
        )
        plan_values["acceptance"].update(
            review_mode=mode,
            reviewer_id="synthetic-external-reviewer",
            reviewer_model="synthetic-local-model",
            evidence_manifest_path=str(evidence),
            evidence_manifest_sha256=sha256_file(evidence),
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
    manifest = json.loads(published["alpha_idea"].with_name("manifest.json").read_bytes())
    assert manifest["review_mode"] == mode
    if mode == "independent_agent_audit":
        assert manifest["human_review"] is None
        audit = manifest["independent_agent_audit"]
        assert audit["evidence"]["evidence_manifest_sha256"] == sha256_file(evidence)
        evidence.write_text("Modified after the review was frozen.")
        old = release_id
        with pytest.raises(ValueError, match="Agent evidence manifest SHA-256 mismatch"):
            build_dual_library_indexes(config, llm=llm, build_plan=strict)
        assert layout.published_version() == release_id
    else:
        assert manifest["human_review"]["reviewed_cards"] == 2
        assert manifest["independent_agent_audit"] is None
    published["remediation"].write_bytes(b"tampered release")
    with pytest.raises(ValueError, match="Pinned remediation archive SHA-256"):
        layout.release_digest(release_id)


def test_local_versions_do_not_share_positive_or_negative_cache_entries(release, monkeypatch):
    config, llm, v1, _ = release
    original = planned_build.annotate_local

    def reject(text, source, *, audit):
        assert audit["alpha_annotation_mode"] == "local_rules_v1"
        if source["page"] == 1:
            raise planned_build.NoMechanism
        return original(text, source, audit=audit)

    monkeypatch.setattr(planned_build, "annotate_local", reject)
    build_dual_library_indexes(config, llm=llm, build_plan=v1)
    cache = Path(v1.cache_dir) / "annotations" / v1.expected_sources[0].sha256
    for path in cache.glob("*.json"):
        row = json.loads(path.read_bytes())
        if row.get("rejected"):
            # Simulate the exact pre-version-dispatch rejection cache key.
            row.pop("alpha_annotation_mode")
            row.pop("ruleset_sha256")
            key = planned_build._annotation_cache_key(
                {name: value for name, value in row.items() if name != "rejected"}
            )
            path.rename(path.with_name(key + ".json"))
            break
    else:
        pytest.fail("Expected an explicitly rejected v1 chunk")
    v2 = BuildPlan.model_validate({**v1.model_dump(), "alpha_annotation_mode": "local_rules_v2"})
    released = build_dual_library_indexes(config, llm=llm, build_plan=v2)
    manifest = json.loads(released["alpha_idea"].with_name("manifest.json").read_bytes())
    assert manifest["alpha_annotation_mode"] == "local_rules_v2"
    assert manifest["annotation_mode"] == "local_rules_v2"
    assert manifest["alpha_sources"]["source.pdf"]["accepted_cards"] == 2
    assert len(manifest["ruleset_sha256"]) == 64
    monkeypatch.setattr(planned_build, "annotate_local", original)
    replayed = build_dual_library_indexes(config, llm=llm, build_plan=v1)
    report = json.loads(replayed["alpha_idea"].with_name("manifest.json").read_bytes())
    assert report["alpha_sources"]["source.pdf"]["quarantined_chunks"] == 1
    assert report["ruleset_sha256"] != manifest["ruleset_sha256"]

    calls = []
    original_v3 = planned_build.annotate_local_v3

    def v3_tagger(text, source, *, audit):
        assert audit["alpha_annotation_mode"] == "local_rules_v3"
        calls.append(source["page"])
        if source["page"] == 3:
            raise planned_build.NoMechanism
        return original_v3(text, source, audit=audit)

    monkeypatch.setattr(planned_build, "annotate_local_v3", v3_tagger)
    v3 = BuildPlan.model_validate({**v1.model_dump(), "alpha_annotation_mode": "local_rules_v3"})
    for _ in range(2):
        released = build_dual_library_indexes(config, llm=llm, build_plan=v3)
        v3_manifest = json.loads(released["alpha_idea"].with_name("manifest.json").read_bytes())
        assert v3_manifest["alpha_annotation_mode"] == "local_rules_v3"
        assert v3_manifest["alpha_sources"]["source.pdf"]["accepted_cards"] == 1
        assert v3_manifest["alpha_sources"]["source.pdf"]["quarantined_chunks"] == 1
        assert v3_manifest["ruleset_sha256"] not in {
            report["ruleset_sha256"],
            manifest["ruleset_sha256"],
        }
    assert calls == [1, 3]
    released = build_dual_library_indexes(config, llm=llm, build_plan=v2)
    v2_replay = json.loads(released["alpha_idea"].with_name("manifest.json").read_bytes())
    assert v2_replay["alpha_sources"]["source.pdf"]["accepted_cards"] == 2


def test_plan_rejects_invalid_annotation_mode_workers_and_unattributed_agent_audit(release):
    _, _, plan, _ = release
    base = plan.model_dump()
    for key, invalid in (("alpha_annotation_mode", "local_typo"), ("ocr_workers", 3)):
        with pytest.raises(ValueError, match=key):
            BuildPlan.model_validate({**base, key: invalid})
    qa = {
        "query_model_config": "config.yaml",
        "remediation_queries_sha256": "0" * 64,
        "alpha_queries": [
            {
                "id": "one",
                "query": "test",
                "language": "en",
                "factor_family": "momentum",
                "want_sources": ["source.pdf"],
            }
        ],
        "review_mode": "independent_agent_audit",
    }
    with pytest.raises(ValueError, match="requires reviewer and evidence metadata"):
        BuildPlan.model_validate({**base, "acceptance": qa})


def test_only_explicit_openai_uses_remote_tagger(release, monkeypatch):
    config, llm, plan, _ = release
    called = []

    def remote(text, source, settings):
        assert settings is llm
        called.append(source["page"])
        return planned_build.annotate_local(text, source)

    monkeypatch.setattr(providers, "annotate", remote)
    build_dual_library_indexes(config, llm=llm, build_plan=plan)
    assert called == []
    values = {**plan.model_dump(), "alpha_annotation_mode": "openai"}
    paths = build_dual_library_indexes(config, llm=llm, build_plan=BuildPlan.model_validate(values))
    assert called == [1, 3]
    manifest = json.loads(paths["alpha_idea"].with_name("manifest.json").read_bytes())
    assert manifest["offline_tagger"] == llm.roles.offline_tagger.model


def test_agent_ocr_review_checks_each_physical_page_not_averaged_cer(tmp_path):
    digest = "a" * 64
    review = tmp_path / "review.yaml"
    evidence = tmp_path / "evidence.yaml"
    alpha = SimpleNamespace(
        positions={"source-card": 0},
        source_positions=[("scan.pdf", 1)],
        cards=[SimpleNamespace(transferability="proxyable")],
    )
    reports = {"scan.pdf": {"parser": "vision_ocr", "parsed_units": [1, 4, 6], "units": 6}}
    content = {
        "alpha_content_sha256": digest,
        "cards": [
            {"chunk_id": "source-card", "faithful": True, "location_correct": True, "no_leak": True}
        ],
        "ocr_pages": [],
    }
    metadata = {
        "schema_version": 1,
        "review_mode": "independent_agent_audit",
        "reviewer_id": "external-reviewer",
        "reviewer_model": "test-model",
        "alpha_content_sha256": digest,
    }

    def qa() -> Acceptance:
        review.write_text(yaml.safe_dump(content))
        review_sha = sha256_file(review)
        evidence.write_text(yaml.safe_dump({**metadata, "reviewed_cards_sha256": review_sha}))
        return Acceptance.model_validate(
            {
                "query_model_config": "synthetic.yaml",
                "remediation_queries_sha256": digest,
                "alpha_queries": [
                    {
                        "id": "one",
                        "query": "test query",
                        "language": "en",
                        "factor_family": "liquidity",
                        "want_sources": ["scan.pdf"],
                    }
                ],
                "review_mode": metadata["review_mode"],
                "reviewer_id": metadata["reviewer_id"],
                "reviewer_model": metadata["reviewer_model"],
                "reviewed_cards": str(review),
                "reviewed_cards_sha256": review_sha,
                "evidence_manifest_path": str(evidence),
                "evidence_manifest_sha256": sha256_file(evidence),
            }
        )

    for page, edits in [(1, 0), (4, 1), (6, 11)]:
        content["ocr_pages"].append(
            {
                "relpath": "scan.pdf",
                "page": page,
                "reference_characters": 100,
                "edit_distance": edits,
            }
        )
        with pytest.raises(ValueError, match="character error rate failed"):
            planned_build._review(qa(), digest, alpha, reports)
    content["ocr_pages"][-1]["edit_distance"] = 10
    assert (
        planned_build._review(qa(), digest, alpha, reports)["ocr_sample_cer"]["scan.pdf"][6] == 0.1
    )


@pytest.fixture
def research_release(release, monkeypatch):
    config, llm, plan, archive = release
    sources = [source.model_dump() for source in plan.expected_sources]
    root = Path(config.libraries.alpha_idea_raw_dir)
    for i in range(39):
        name = f"source-{i}.pdf"
        (root / name).write_text(f"Synthetic source {i}")
        sources.append({**sources[0], "relpath": name, "sha256": sha256_file(root / name)})
    sources[-1].update(parser="vision_ocr", coverage_policy={"expected_units": 3})
    scan = sources[-1]["relpath"]
    monkeypatch.setattr(
        planned_build,
        "load_vision_ocr",
        lambda *args, **kwargs: PhysicalPDF(
            ["Past winners continue to outperform in equity markets."] * 3, {}
        ),
    )
    values = {**plan.model_dump(), "expected_sources": sources}
    preview_plan = BuildPlan.model_validate(values)
    preview = build_dual_library_indexes(config, llm=llm, build_plan=preview_plan)
    manifest = json.loads(preview["alpha_idea"].with_name("manifest.json").read_bytes())
    digest = manifest["alpha_content_sha256"]
    alpha = planned_build.verify_index(
        preview["alpha_idea"], LibraryType.ALPHA_IDEA, llm.embedding.model
    )
    sample = {
        source: chunk.chunk_id
        for (source, _), chunk in zip(alpha.source_positions, alpha.cards, strict=True)
    }
    cards = [
        {
            "chunk_id": chunk_id,
            "faithful": i % 2 == 0,
            "location_correct": i != 0,
            "no_leak": True,
        }
        for i, chunk_id in enumerate(sample.values())
    ]
    pages = [
        {"relpath": scan, "page": i, "reference_characters": 100, "edit_distance": edits}
        for i, edits in enumerate((0, 10, 16), 1)
    ]
    review = archive.parent / "review.yaml"
    evidence = archive.parent / "evidence.yaml"
    identity = {
        "review_mode": "independent_agent_audit",
        "reviewer_id": "synthetic-independent-reviewer",
        "reviewer_model": "synthetic-local-model",
    }
    layout = IndexLayout(config)
    old = "a" * 32
    layout.pointer.write_text(old)
    monkeypatch.setattr(planned_build, "_query_settings", lambda *args: llm)

    def make_plan():
        review.write_text(
            yaml.safe_dump({"alpha_content_sha256": digest, "cards": cards, "ocr_pages": pages})
        )
        review_sha = sha256_file(review)
        evidence.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    **identity,
                    "alpha_content_sha256": digest,
                    "reviewed_cards_sha256": review_sha,
                }
            )
        )
        return BuildPlan.model_validate(
            {
                **values,
                "release": "research_audited",
                "acceptance": {
                    **identity,
                    "query_model_config": "synthetic.yaml",
                    "remediation_queries_sha256": "0" * 64,
                    "reviewed_cards": str(review),
                    "reviewed_cards_sha256": review_sha,
                    "evidence_manifest_path": str(evidence),
                    "evidence_manifest_sha256": sha256_file(evidence),
                    "alpha_queries": [
                        {
                            "id": str(i),
                            "query": f"synthetic {i}",
                            "language": "en" if i % 2 else "zh",
                            "factor_family": list(FactorFamily)[i % 8].value,
                            "want_sources": [scan if i == 3 else "source.pdf"],
                            "transferability": "direct" if i % 2 else "proxyable",
                            "slice": {1: "formula", 2: "negation", 3: "ocr"}.get(i, "topic"),
                            "want_chunk_ids": [sample["source.pdf"]] if i in {1, 2} else [],
                        }
                        for i in range(20)
                    ],
                },
            }
        )

    def accept(config, llm, plan, qa, version, alpha, remediation, slugs):
        assert layout.published_version() == old
        pinned = HybridRetriever(config, llm, index_version=version)
        planned_build._source_context(pinned, alpha, remediation)
        if not qa_results:
            raise ValueError("Staging did not meet alpha Top-5 acceptance")
        return qa_results

    qa_results = {"alpha_top5": 0.8}
    monkeypatch.setattr(planned_build, "_accept", accept)
    return config, llm, layout, old, preview, make_plan, cards, pages, qa_results


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("no_leak", "no_leak == 100%"),
        ("retrieval", "alpha Top-5 acceptance"),
        ("audit_coverage", "audit coverage of every source"),
        ("source_coverage", "Source coverage failed"),
        ("ocr_sample_count", "OCR sample count"),
        ("evidence_digest", "Agent evidence manifest SHA-256 mismatch"),
    ],
)
def test_research_audited_rejects_hard_gate_failures(research_release, failure, message):
    config, llm, layout, old, preview, make_plan, cards, pages, qa_results = research_release
    if failure == "no_leak":
        cards[0]["no_leak"] = False
    elif failure == "retrieval":
        qa_results.clear()
    elif failure == "audit_coverage":
        cards.pop()
    elif failure == "ocr_sample_count":
        pages.pop()
    plan = make_plan()
    if failure == "source_coverage":
        plan.expected_sources[0].coverage_policy.min_searchable_cards = 100
    elif failure == "evidence_digest":
        Path(plan.acceptance.evidence_manifest_path).write_text("tampered evidence")
    with pytest.raises(ValueError, match=message):
        build_dual_library_indexes(config, llm=llm, build_plan=plan)
    assert layout.published_version() == old
    for path in preview.values():
        assert list(path.parent.parent.iterdir()) == [path.parent]


def test_research_audited_publishes_real_caveats_and_pins_both_archives(
    research_release, monkeypatch
):
    config, llm, layout, old, preview, make_plan, *_ = research_release
    plan = make_plan()
    with pytest.raises(ValueError, match="all 40 allowlisted sources"):
        values = plan.model_dump()
        BuildPlan.model_validate({**values, "expected_sources": values["expected_sources"][:-1]})
    with pytest.raises(ValueError, match="an independent agent audit"):
        build_dual_library_indexes(
            config, llm=llm, build_plan=plan.model_copy(update={"acceptance": None})
        )
    strict = BuildPlan.model_validate({**plan.model_dump(), "release": "strict"})
    with pytest.raises(ValueError, match="faithfulness, location or redaction failed"):
        build_dual_library_indexes(config, llm=llm, build_plan=strict)
    assert layout.published_version() == old
    with pytest.raises(ValueError, match="pinned strict or research-audited release"):
        layout.release_digest(preview["alpha_idea"].parent.name)

    replacements = []
    replace = planned_build.os.replace

    def observe_replace(src, dest):
        if dest == layout.pointer:
            assert layout.published_version() == old
            version = src.read_text(encoding="ascii")
            assert layout.release_digest(version)
            replacements.append(version)
        replace(src, dest)

    monkeypatch.setattr(planned_build.os, "replace", observe_replace)
    published = build_dual_library_indexes(config, llm=llm, build_plan=plan)
    release_id = published["alpha_idea"].parent.name
    assert replacements == [release_id]
    assert layout.published_version() == release_id
    assert layout.published() == published
    manifest_path = published["alpha_idea"].with_name("manifest.json")
    assert layout.release_digest(release_id) == sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["release"] == "research_audited"
    assert manifest["review_mode"] == "independent_agent_audit"
    assert manifest["human_review"] is None
    audit = manifest["independent_agent_audit"]
    assert audit["evidence"]["evidence_manifest_sha256"] == plan.acceptance.evidence_manifest_sha256
    assert audit["reviewed_cards"] == 40
    assert audit["faithful_count"] == 20
    assert audit["faithful_fraction"] == 0.5
    assert audit["location_correct_count"] == 39
    assert audit["no_leak_count"] == 40
    assert audit["ocr_cer_passed"] == 2
    assert audit["ocr_cer_total"] == 3
    assert audit["ocr_cer_max"] == 0.16
    assert audit["strict_gate_met"] is False
    assert len(audit["audit_caveats"]) == 3
    for library, path in published.items():
        assert manifest["archives"][library]["sha256"] == sha256_file(path)
