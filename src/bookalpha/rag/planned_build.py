"""Build into a private staging version and publish only after inspecting both archives."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import ZipFile

import yaml
from pydantic import Field

from bookalpha.config import LLMConfig, RAGConfig, load_llm_config
from bookalpha.schemas import ChunkMetadata, KnowledgeCard, LibraryType

from . import providers
from .build_plan import (
    PARSER_VERSION,
    Acceptance,
    AnnotationMode,
    BuildPlan,
    Digest,
    ExpectedSource,
    PlanModel,
)
from .certified import check_remediation_queries, import_certified, verify_index
from .index import IndexLayout, LibraryIndex, write_index
from .ingest import Section, _epub_section_chunks, _records
from .local_tags import (
    RULE_VERSION,
    RULES,
    NoMechanism,
    annotate_local,
    annotate_local_v2,
    annotate_local_v3,
)
from .local_tags_v2 import RULESET_SHA256, VERSION_V2
from .local_tags_v3 import RULESET_V3_SHA256, VERSION_V3
from .parsing import prose_passages
from .pdf import load_poppler, load_vision_ocr, private_cache, save_private_json, sha256_file
from .retriever import HybridRetriever

_IDEA = LibraryType.ALPHA_IDEA
_REMEDY = LibraryType.REMEDIATION
_ANNOTATION_SCHEMA_VERSION = 1
_V1_RULESET_SHA256 = hashlib.sha256(repr(RULES).encode()).hexdigest()


def _annotation_identity(mode: AnnotationMode, llm: LLMConfig) -> dict[str, str | None]:
    if mode == "openai":
        return {"rule_version": llm.roles.offline_tagger.model, "ruleset_sha256": None}
    version, digest = {
        "local_rules_v1": (RULE_VERSION, _V1_RULESET_SHA256),
        "local_rules_v2": (VERSION_V2, RULESET_SHA256),
        "local_rules_v3": (VERSION_V3, RULESET_V3_SHA256),
    }[mode]
    return {"rule_version": version, "ruleset_sha256": digest}


def _annotation_cache_key(audit: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(audit, sort_keys=True).encode()).hexdigest()


def _cached_annotation(path: Path, text: str, *, strict: bool) -> providers.Annotation | None:
    try:
        prior = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if prior.get("rejected"):
        raise NoMechanism("Cached absence of an eligible mechanism")
    if prior.get("annotation"):
        return providers.validate_annotation(
            providers.Annotation.model_validate(prior["annotation"]),
            source_text=text,
            strict=strict,
        )
    return None


def _qualified_text(text: str, minimum: int) -> bool:
    lines = [line.strip() for line in text.splitlines() if sum(c.isalnum() for c in line) >= 8]
    return sum(c.isalnum() for c in "\n".join(lines)) >= minimum


def _extract(
    path: Path,
    expected: ExpectedSource,
    config: RAGConfig,
    cache: Path,
    *,
    ocr_workers: int = 1,
) -> tuple[list[tuple[str, Iterator[Section]]], dict[str, Any]]:
    if expected.parser == "epub":
        from .epub import read_epub

        return [
            (
                "\n".join(section.paragraphs),
                _epub_section_chunks(section, expected.relpath, config),
            )
            for section in read_epub(path)
        ], {}

    pdf = (
        load_poppler(path)
        if expected.parser == "poppler"
        else load_vision_ocr(
            path,
            cache_dir=cache,
            languages=expected.language,
            ocr_workers=ocr_workers,
        )
    )

    def chunks(page: int, text: str) -> Iterator[Section]:
        for _, chunk in prose_passages(text, config.chunking):
            yield expected.relpath, pdf.chapter(page), page, None, chunk

    # Split within a physical page. No PDF text is interpreted as Markdown directives.
    return [(text, chunks(page, text)) for page, text in enumerate(pdf.pages, 1)], {
        "outline_pages": len(pdf.outline),
        "failed_pages": pdf.failed_pages,
        "warnings": pdf.warnings,
        "ocr_cache_hits": pdf.cache_hits,
        "ocr_settings": pdf.settings,
    }


def _alpha_records(
    config: RAGConfig,
    llm: LLMConfig,
    plan: BuildPlan,
    cache: Path,
    positions: list[tuple[str, int]],
    reports: dict[str, Any],
) -> Iterator[tuple[ChunkMetadata, KnowledgeCard]]:
    root = Path(config.libraries.alpha_idea_raw_dir).resolve(strict=True)
    # Do not traverse or open anything outside the exact allowlist.
    for expected in sorted(plan.expected_sources, key=lambda source: source.relpath):
        yield from _alpha_source_records(
            expected, root, config, llm, plan, cache, positions, reports
        )


def _alpha_source_records(
    expected: ExpectedSource,
    root: Path,
    config: RAGConfig,
    llm: LLMConfig,
    plan: BuildPlan,
    cache: Path,
    positions: list[tuple[str, int]],
    reports: dict[str, Any],
) -> Iterator[tuple[ChunkMetadata, KnowledgeCard]]:
    path = (root / expected.relpath).resolve(strict=True)
    if not path.is_relative_to(root) or sha256_file(path) != expected.sha256:
        raise ValueError(f"Source SHA-256 or path mismatch: {expected.relpath}")
    units, parser_details = _extract(
        path, expected, config, private_cache(cache / "ocr"), ocr_workers=plan.ocr_workers
    )
    policy = expected.coverage_policy
    exceptions = set(policy.except_units)
    if not exceptions <= set(range(1, len(units) + 1)):
        raise ValueError(f"Source coverage exception out of range: {expected.relpath}")
    pages: set[int] = set()
    parsed: set[int] = set()
    searchable_count = accepted = rejected = ordinal = unit = 0
    audit_cache = private_cache(private_cache(cache / "annotations") / expected.sha256)
    # Persist a private snapshot, including passages not eligible for the retrieval index.
    save_private_json(
        audit_cache / f"{expected.parser}-{PARSER_VERSION}.json",
        {"source": expected.relpath, "units": [text for text, _ in units]},
    )
    mode = plan.alpha_annotation_mode
    identity = _annotation_identity(mode, llm)

    def remote(text: str, source: dict[str, Any], *, audit: dict[str, Any]) -> providers.Annotation:
        return providers.validate_annotation(
            providers.annotate(text, source, llm), source_text=text
        )

    dispatch: dict[AnnotationMode, Callable[..., providers.Annotation]] = {
        "local_rules_v1": annotate_local,
        "local_rules_v2": annotate_local_v2,
        "local_rules_v3": annotate_local_v3,
        "openai": remote,
    }
    annotate = dispatch[mode]

    def sections() -> Iterator[Section]:
        nonlocal ordinal, unit
        for unit, (unit_text, unit_chunks) in enumerate(units, 1):
            if _qualified_text(unit_text, policy.min_content_chars):
                parsed.add(unit)
            elif ordinal:
                # A physically blank page interrupts source adjacency too.
                ordinal += 1
            for section in unit_chunks:
                ordinal += 1
                yield section

    def tag(text: str, source: dict[str, Any]) -> providers.Annotation:
        nonlocal rejected
        audit: dict[str, Any] = {
            "source": expected.relpath,
            "source_sha256": expected.sha256,
            "unit": unit,
            "ordinal": ordinal,
            "parser": expected.parser,
            "parser_version": PARSER_VERSION,
            "parser_settings": parser_details.get("ocr_settings", {}),
            "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "schema_version": _ANNOTATION_SCHEMA_VERSION,
            "rule_version": identity["rule_version"],
            "source_location": source,
        }
        # Replay legacy v1 entries only in v1; other modes cannot see those rejects.
        legacy = (
            audit_cache / (_annotation_cache_key(audit) + ".json") if mode == RULE_VERSION else None
        )
        audit.update(alpha_annotation_mode=mode, **identity)
        cached = audit_cache / (_annotation_cache_key(audit) + ".json")
        replayed = False
        try:
            if mode != "openai":
                for candidate in (cached, legacy):
                    if candidate is None or not candidate.is_file():
                        continue
                    replayed = True
                    if prior := _cached_annotation(
                        candidate, text, strict=mode in {"local_rules_v2", "local_rules_v3"}
                    ):
                        return prior
                    replayed = False
            tags = annotate(text, source, audit=audit)
            audit["annotation"] = tags.model_dump(mode="json")
            return tags
        except (NoMechanism, providers.UnsafeAnnotation) as exc:
            audit["rejected"] = type(exc).__name__
            rejected += 1
            raise
        finally:
            if not replayed and not cached.exists():
                save_private_json(cached, audit)

    for chunk, card in _records(sections(), _IDEA, llm, tagger=tag):
        positions.append((expected.relpath, ordinal))
        accepted += 1
        if card.transferability != "non_transferable" and unit not in exceptions:
            pages.add(unit)
            searchable_count += 1
        yield chunk, card

    required = set(range(1, len(units) + 1)) - exceptions
    parsed_fraction = len(parsed & required) / max(1, len(required))
    searchable_fraction = len(pages & required) / max(1, len(required))
    tercile = max(1, len(units) // 3)
    segments = (
        range(1, tercile + 1),
        range(tercile + 1, len(units) - tercile + 1),
        range(len(units) - tercile + 1, len(units) + 1),
    )
    checks = {
        "unit_count": policy.expected_units in {None, len(units)},
        "parsed_fraction": parsed_fraction >= policy.min_parsed_fraction,
        "searchable_fraction": searchable_fraction >= policy.min_searchable_fraction,
        "searchable_cards": searchable_count >= policy.min_searchable_cards,
        "opening_middle_end": not policy.require_terciles
        or all(not (set(segment) & required) or bool(set(segment) & pages) for segment in segments),
        "no_failed_ocr": not parser_details.get("failed_pages"),
    }
    if sha256_file(path) != expected.sha256:
        raise ValueError(f"Source changed during extraction: {expected.relpath}")
    reports[expected.relpath] = {
        **expected.model_dump(mode="json"),
        **parser_details,
        "units": len(units),
        "parsed_units": sorted(parsed),
        "searchable_units": sorted(pages),
        "total_chunks": accepted + rejected,
        "accepted_cards": accepted,
        "quarantined_chunks": rejected,
        "searchable_cards": searchable_count,
        "parsed_fraction": parsed_fraction,
        "searchable_fraction": searchable_fraction,
        "checks": checks,
    }
    if plan.release != "preview" and not all(checks.values()):
        failed = ", ".join(key for key, passed in checks.items() if not passed)
        raise ValueError(f"Source coverage failed for {expected.relpath}: {failed}")


class _ReviewRow(PlanModel):
    chunk_id: str
    faithful: bool
    location_correct: bool
    no_leak: bool


class _OCRReview(PlanModel):
    relpath: str
    page: int = Field(ge=1)
    reference_characters: int = Field(ge=1)
    edit_distance: int = Field(ge=0)


class _Review(PlanModel):
    alpha_content_sha256: Digest
    cards: list[_ReviewRow] = Field(min_length=1)
    ocr_pages: list[_OCRReview] = Field(default_factory=list)


class _AgentEvidence(PlanModel):
    schema_version: Literal[1]
    review_mode: Literal["independent_agent_audit"]
    reviewer_id: str
    reviewer_model: str
    alpha_content_sha256: Digest
    reviewed_cards_sha256: Digest


def _review(
    qa: Acceptance,
    digest: str,
    alpha: LibraryIndex,
    reports: dict[str, Any],
    *,
    research_audited: bool = False,
) -> dict[str, Any] | None:
    if not qa.reviewed_cards:
        return None
    path = Path(qa.reviewed_cards)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != qa.reviewed_cards_sha256:
        raise ValueError("Card review SHA-256 mismatch")
    review = _Review.model_validate(yaml.safe_load(data))
    if review.alpha_content_sha256 != digest:
        raise ValueError("Review is not for this exact alpha content")
    evidence = None
    if qa.review_mode == "independent_agent_audit":
        assert qa.evidence_manifest_path
        payload = Path(qa.evidence_manifest_path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != qa.evidence_manifest_sha256:
            raise ValueError("Agent evidence manifest SHA-256 mismatch")
        evidence = _AgentEvidence.model_validate(yaml.safe_load(payload))
        if (
            evidence.reviewer_id != qa.reviewer_id
            or evidence.reviewer_model != qa.reviewer_model
            or evidence.alpha_content_sha256 != digest
            or evidence.reviewed_cards_sha256 != qa.reviewed_cards_sha256
        ):
            raise ValueError("Agent evidence does not bind this reviewer, content and review")
    ids = {row.chunk_id for row in review.cards}
    if len(ids) != len(review.cards) or not ids <= alpha.positions.keys():
        raise ValueError("Card review references duplicate or unknown cards")
    reviewed_sources = {
        alpha.source_positions[index][0]
        for index in (alpha.positions[chunk_id] for chunk_id in ids)
        if evidence is None or alpha.cards[index].transferability != "non_transferable"
    }
    faithful_count = sum(row.faithful for row in review.cards)
    location_correct_count = sum(row.location_correct for row in review.cards)
    no_leak_count = sum(row.no_leak for row in review.cards)
    faithful = faithful_count / len(ids)
    if research_audited:
        if evidence is None or reviewed_sources != reports.keys():
            raise ValueError("Research-audited publication requires audit coverage of every source")
        if no_leak_count != len(ids):
            raise ValueError("Research-audited publication requires no_leak == 100%")
    elif (
        faithful < 0.9
        or location_correct_count != len(ids)
        or no_leak_count != len(ids)
        or reviewed_sources != reports.keys()
    ):
        raise ValueError("Review coverage, faithfulness, location or redaction failed")
    ocr_sources = {name for name, row in reports.items() if row["parser"] == "vision_ocr"}
    ocr_cer: dict[str, dict[int, float]] = {name: {} for name in ocr_sources}
    for ocr in review.ocr_pages:
        if (
            ocr.relpath not in ocr_sources
            or ocr.page in ocr_cer[ocr.relpath]
            or (ocr.page not in reports[ocr.relpath]["parsed_units"])
        ):
            raise ValueError("OCR review references an unknown, duplicate or empty page")
        ocr_cer[ocr.relpath][ocr.page] = ocr.edit_distance / ocr.reference_characters
    cer_limit = 0.1
    for source, pages in ocr_cer.items():
        minimum = 3 if evidence else min(3, reports[source]["units"])
        if len(pages) < minimum or (not research_audited and max(pages.values()) > cer_limit):
            raise ValueError(f"OCR sample count or character error rate failed: {source}")
    result: dict[str, Any] = {
        "faithful_fraction": faithful,
        "reviewed_cards": len(ids),
        "ocr_sample_cer": ocr_cer,
    }
    if evidence:
        result["evidence"] = {
            **evidence.model_dump(mode="json"),
            "evidence_manifest_sha256": qa.evidence_manifest_sha256,
        }
    if research_audited:
        cer = [value for pages in ocr_cer.values() for value in pages.values()]
        cer_passed = sum(value <= cer_limit for value in cer)
        caveats = []
        if faithful < 0.9:
            caveats.append("Reviewed card faithfulness is below the strict 90% threshold.")
        if location_correct_count != len(ids):
            caveats.append("Some reviewed cards have incorrect source locations.")
        if cer_passed != len(cer):
            caveats.append("Some reviewed physical OCR pages exceed 10% character error.")
        result.update(
            faithful_count=faithful_count,
            location_correct_count=location_correct_count,
            no_leak_count=no_leak_count,
            ocr_cer_passed=cer_passed,
            ocr_cer_total=len(cer),
            ocr_cer_max=max(cer, default=None),
            strict_gate_met=not caveats,
            audit_caveats=caveats,
        )
    return result


def _source_context(
    retriever: HybridRetriever,
    alpha: LibraryIndex,
    remediation: LibraryIndex,
) -> None:
    for db in (alpha, remediation):
        center = next(
            (
                raw
                for raw, other in zip(db.chunks, db.chunks[1:], strict=False)
                if raw.book == other.book and raw.chapter == other.chapter
            ),
            db.chunks[0],
        )
        raw_ctx = retriever.get_context(center.chunk_id)
        card_ctx = retriever.get_context(center.chunk_id, include_raw_formula=False)
        if (
            raw_ctx.center_chunk != center
            or card_ctx.center_chunk.text != center.mechanism_summary
            or [c.chunk_id for c in raw_ctx.next_chunks]
            != [c.chunk_id for c in card_ctx.next_chunks]
            or any(
                c.library_type != center.library_type
                or c.chapter != center.chapter
                or c.text != c.mechanism_summary
                for c in [*card_ctx.previous_chunks, *card_ctx.next_chunks]
            )
        ):
            raise ValueError("Staging context source isolation or card redaction failed")


def _query_settings(qa: Acceptance, llm: LLMConfig) -> LLMConfig:
    query = load_llm_config(qa.query_model_config)
    if query.embedding.model != llm.embedding.model or query.rerank.model != llm.rerank.model:
        raise ValueError("Staging query and passage models must match")
    passage, query_url, rerank = (
        urlsplit(os.environ.get(endpoint.base_url_env, ""))
        for endpoint in (llm.embedding, query.embedding, query.rerank)
    )
    if (
        any(
            url.scheme != "http"
            or url.hostname not in providers.LOOPBACK
            or url.username
            or url.password
            or url.query
            or url.fragment
            for url in (passage, query_url, rerank)
        )
        or passage.netloc != query_url.netloc
        or (passage.path.rstrip("/"), query_url.path.rstrip("/"), rerank.path.rstrip("/"))
        != ("/passage", "/query", "")
    ):
        raise ValueError("Staging requires local E5 /passage and /query and a local reranker")
    return query


def _accept(
    config: RAGConfig,
    query: LLMConfig,
    plan: BuildPlan,
    qa: Acceptance,
    version: str,
    alpha: LibraryIndex,
    remediation: LibraryIndex,
    slugs: dict[str, str],
) -> dict[str, Any]:
    if config.retrieval.top_k != 5 or not 5 <= config.retrieval.rerank_candidates <= 64:
        raise ValueError("Staging acceptance requires top_k=5 with bounded reranking")
    retriever = HybridRetriever(config, query, index_version=version)
    artifact = (Path(plan.remediation.bundle_dir) / "queries.yaml").read_bytes()
    if hashlib.sha256(artifact).hexdigest() != qa.remediation_queries_sha256:
        raise ValueError("Remediation acceptance query manifest SHA-256 mismatch")
    remediation_queries = check_remediation_queries(yaml.safe_load(artifact))
    if any(row.want not in slugs.values() for row in remediation_queries):
        raise ValueError("Remediation acceptance references an unknown card")
    ranks = {}
    retrieved = set()
    for row in remediation_queries:
        hits = retriever.search_remediation(row.symptoms, row.query)
        if any(
            item.library_type != _REMEDY
            or item.text is not None
            or not item.is_card
            or row.symptoms
            and not set(row.symptoms).intersection(item.decay_symptoms)
            for item in hits
        ):
            raise ValueError("Remediation search. Library boundary or symptom filter violated")
        ranking = [slugs[hit.chunk_id] for hit in hits]
        retrieved.update(ranking)
        ranks[row.id] = ranking.index(row.want) + 1 if row.want in ranking else None
    if (
        sum(rank == 1 for rank in ranks.values()) < 19
        or any(rank is None or rank > 3 for rank in ranks.values())
        or retrieved != set(slugs.values())
        or retriever.search_remediation(["UNKNOWN_SYMPTOM"], "anything")
    ):
        raise ValueError("Staging did not reproduce certified remediation retrieval")
    alpha_ranks = {}
    for alpha_query in qa.alpha_queries:
        hits = retriever.search_alpha_ideas(alpha_query.query, view="mechanism_card", top_k=5)
        if any(
            item.library_type != _IDEA or item.text is not None or not item.is_card for item in hits
        ):
            raise ValueError("Alpha search returned out-of-library or raw source evidence")
        alpha_ranks[alpha_query.id] = next(
            (
                rank
                for rank, hit in enumerate(hits, 1)
                if alpha.source_positions[alpha.positions[hit.chunk_id]][0]
                in alpha_query.want_sources
                and hit.factor_family == alpha_query.factor_family
                and (
                    not alpha_query.transferability
                    or hit.transferability == alpha_query.transferability
                )
                and (not alpha_query.want_chunk_ids or hit.chunk_id in alpha_query.want_chunk_ids)
            ),
            None,
        )
    top5 = sum(rank is not None for rank in alpha_ranks.values()) / len(alpha_ranks)
    if top5 < qa.min_alpha_top5:
        raise ValueError("Staging did not meet alpha Top-5 acceptance")
    _source_context(retriever, alpha, remediation)
    return {"alpha_top5": top5, "alpha_ranks": alpha_ranks, "remediation_ranks": ranks}


def build_planned_indexes(config: RAGConfig, llm: LLMConfig, plan: BuildPlan) -> dict[str, Path]:
    if plan.release == "research_audited":
        # Callers can mutate a BuildPlan after loading it; recheck the publication policy.
        plan = BuildPlan.model_validate(plan.model_dump())
    layout = IndexLayout(config)
    bundle = Path(plan.remediation.bundle_dir).resolve()
    alpha_raw = Path(config.libraries.alpha_idea_raw_dir).resolve()
    remedy_raw = Path(config.libraries.remediation_raw_dir).resolve()
    cache = Path(plan.cache_dir).expanduser().absolute()
    for output in [*layout.directories.values(), cache.resolve()]:
        for source in (bundle, alpha_raw, remedy_raw):
            if output.is_relative_to(source) or source.is_relative_to(output):
                raise ValueError("Build outputs and cache must be separate from source directories")
    if cache.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Place the source-text cache outside the source checkout")
    qa = plan.acceptance
    embedding_url = urlsplit(os.environ.get(llm.embedding.base_url_env, ""))
    if (
        embedding_url.hostname not in providers.LOOPBACK
        or embedding_url.scheme != "http"
        or embedding_url.path.rstrip("/") != "/passage"
        or any(
            (
                embedding_url.username,
                embedding_url.password,
                embedding_url.query,
                embedding_url.fragment,
            )
        )
    ):
        raise ValueError("Planned builds require a local /passage embedding endpoint")
    query = _query_settings(qa, llm) if qa else None
    cache = private_cache(cache)
    version = uuid4().hex
    paths = layout.archives(version)
    with layout.publish_lock(), ExitStack() as cleanup:
        if plan.release == "preview" and layout.pointer.exists():
            raise ValueError("Preview builds must use separate, unpublished index directories")
        for path in paths.values():
            path.parent.parent.mkdir(parents=True, exist_ok=True)
            path.parent.mkdir(mode=0o700)
            cleanup.callback(path.parent.rmdir)
            cleanup.callback(path.unlink, missing_ok=True)
        slugs = import_certified(plan.remediation, paths[_REMEDY], remedy_raw, llm)
        positions: list[tuple[str, int]] = []
        reports: dict[str, Any] = {}
        write_index(
            paths[_IDEA],
            _alpha_records(config, llm, plan, cache, positions, reports),
            llm,
            source_positions=positions,
        )
        alpha = verify_index(paths[_IDEA], _IDEA, llm.embedding.model)
        remedy = verify_index(paths[_REMEDY], _REMEDY, llm.embedding.model)
        if alpha.positions.keys() & remedy.positions.keys():
            raise ValueError("Chunk IDs must be unique across libraries")
        with ZipFile(paths[_IDEA]) as archive, archive.open("records.jsonl") as stream:
            # Stable between builds, unlike ZIP timestamps and version IDs.
            content_hash = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                content_hash.update(block)
            digest = content_hash.hexdigest()
        qa_results = (
            _accept(config, query, plan, qa, version, alpha, remedy, slugs)
            if (qa and query)
            else None
        )
        review = (
            _review(qa, digest, alpha, reports, research_audited=plan.release == "research_audited")
            if qa
            else None
        )
        review_mode = qa.review_mode if qa else "human_attestation"
        manifest = paths[_IDEA].with_name("manifest.json")
        cleanup.callback(manifest.unlink, missing_ok=True)
        save_private_json(
            manifest,
            {
                "schema_version": 1,
                "version": version,
                "release": plan.release,
                "archives": {
                    lib.value: {
                        "sha256": sha256_file(path),
                        "count": len(alpha.chunks if lib == _IDEA else remedy.chunks),
                    }
                    for lib, path in paths.items()
                },
                "alpha_content_sha256": digest,
                "alpha_sources": reports,
                "annotation_mode": plan.alpha_annotation_mode,
                "alpha_annotation_mode": plan.alpha_annotation_mode,
                **_annotation_identity(plan.alpha_annotation_mode, llm),
                "annotation_schema_version": _ANNOTATION_SCHEMA_VERSION,
                "parser_version": PARSER_VERSION,
                "ocr_workers": plan.ocr_workers,
                "platform": platform.platform(),
                "chunking": config.chunking.model_dump(mode="json"),
                "retrieval": config.retrieval.model_dump(mode="json"),
                "embedding_model": llm.embedding.model,
                "rerank_model": llm.rerank.model,
                "offline_tagger": (
                    llm.roles.offline_tagger.model
                    if plan.alpha_annotation_mode == "openai"
                    else None
                ),
                "acceptance": qa_results,
                "review_mode": review_mode,
                "human_review": review if review_mode == "human_attestation" else None,
                "independent_agent_audit": review
                if review_mode == "independent_agent_audit"
                else None,
                "acceptance_policy": qa.model_dump(mode="json") if qa else None,
            },
        )
        if plan.release != "preview":
            with NamedTemporaryFile(dir=layout.pointer.parent, delete=False) as pointer:
                pending = Path(pointer.name)
                cleanup.callback(pending.unlink, missing_ok=True)
                pointer.write(version.encode("ascii"))
                pointer.flush()
                os.fsync(pointer.fileno())
            os.replace(pending, layout.pointer)
        cleanup.pop_all()
    return {lib.value: path for lib, path in paths.items()}
