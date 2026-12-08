"""Versioned inputs and acceptance criteria for an opt-in dual-library build."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bookalpha.schemas import FactorFamily, Transferability

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Ratio = Annotated[float, Field(ge=0, le=1)]
PARSER_VERSION = "physical-pages-v1"
AnnotationMode = Literal["local_rules_v1", "local_rules_v2", "local_rules_v3", "openai"]
ReviewMode = Literal["human_attestation", "independent_agent_audit"]


class PlanModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CoveragePolicy(PlanModel):
    expected_units: int | None = Field(default=None, ge=1)
    min_content_chars: int = Field(default=40, ge=1)
    min_parsed_fraction: Ratio = 0.8
    min_searchable_fraction: Ratio = 0.2
    min_searchable_cards: int = Field(default=1, ge=1)
    require_terciles: bool = True
    # 1-based physical pages or retained EPUB sections pre-reviewed as non-content.
    except_units: dict[Annotated[int, Field(ge=1)], Annotated[str, Field(min_length=1)]] = Field(
        default_factory=dict
    )


class ExpectedSource(PlanModel):
    relpath: str
    sha256: Digest
    parser: Literal["epub", "poppler", "vision_ocr"]
    language: Literal["zh-Hans,en-US", "en-US"]
    coverage_policy: CoveragePolicy = Field(default_factory=CoveragePolicy)

    @field_validator("relpath")
    @classmethod
    def safe_relpath(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in value
            or "\0" in value
            or path.as_posix() != value
        ):
            raise ValueError("Expected a canonical relative POSIX source path")
        return value

    @model_validator(mode="after")
    def validate_suffix(self) -> ExpectedSource:
        if Path(self.relpath).suffix.lower() != (".epub" if self.parser == "epub" else ".pdf"):
            raise ValueError("Source path extension does not match the planned parser")
        return self


class CertifiedArchive(PlanModel):
    mode: Literal["certified_archive"]
    bundle_dir: str = Field(min_length=1)
    expected_archive_sha256: Digest


class AlphaQuery(PlanModel):
    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    language: Literal["zh", "en"]
    want_sources: list[str] = Field(min_length=1)
    want_chunk_ids: list[str] = Field(default_factory=list)
    factor_family: Literal[
        "reversal",
        "momentum",
        "volatility",
        "liquidity",
        "volume_price",
        "higher_moment",
        "structure",
        "risk_control",
    ]
    transferability: Literal["direct", "proxyable"] | None = None
    # Negative and formula slices require independent expected card IDs, not a topic guess.
    slice: Literal["topic", "ocr", "negation", "formula"] = "topic"


class Acceptance(PlanModel):
    query_model_config: str = Field(min_length=1)
    remediation_queries_sha256: Digest
    alpha_queries: list[AlphaQuery] = Field(min_length=1)
    reviewed_cards: str | None = Field(default=None, min_length=1)
    reviewed_cards_sha256: Digest | None = None
    review_mode: ReviewMode = "human_attestation"
    reviewer_id: str | None = Field(default=None, min_length=1)
    reviewer_model: str | None = Field(default=None, min_length=1)
    evidence_manifest_path: str | None = Field(default=None, min_length=1)
    evidence_manifest_sha256: Digest | None = None
    min_alpha_top5: Ratio = 0.8

    @model_validator(mode="after")
    def validate_review(self) -> Acceptance:
        if (self.reviewed_cards is None) != (self.reviewed_cards_sha256 is None):
            raise ValueError("Provide both the card review path and its SHA-256")
        agent_metadata = (
            self.reviewer_id,
            self.reviewer_model,
            self.evidence_manifest_path,
            self.evidence_manifest_sha256,
        )
        if self.review_mode == "independent_agent_audit":
            if not self.reviewed_cards or not all(
                value and value.strip() for value in agent_metadata
            ):
                raise ValueError("Independent agent audit requires reviewer and evidence metadata")
        elif any(value is not None for value in agent_metadata):
            raise ValueError("Agent audit metadata requires independent_agent_audit")
        if len({row.id for row in self.alpha_queries}) != len(self.alpha_queries):
            raise ValueError("Duplicate alpha query IDs")
        return self


class BuildPlan(PlanModel):
    schema_version: Literal[1]
    release: Literal["preview", "research_audited", "strict"]
    expected_sources: list[ExpectedSource] = Field(min_length=1)
    alpha_annotation_mode: AnnotationMode
    ocr_workers: int = Field(default=1, ge=1, le=2)
    remediation: CertifiedArchive
    cache_dir: str = Field(min_length=1)
    acceptance: Acceptance | None = None

    @model_validator(mode="after")
    def validate_plan(self) -> BuildPlan:
        paths = {source.relpath: source.parser for source in self.expected_sources}
        if len(paths) != len(self.expected_sources):
            raise ValueError("Duplicate expected source paths")
        qa = self.acceptance
        if self.release == "research_audited":
            if len(paths) != 40:
                raise ValueError("Research-audited publication requires all 40 allowlisted sources")
            if not qa or qa.review_mode != "independent_agent_audit":
                raise ValueError("Research-audited publication requires an independent agent audit")
        if self.release != "preview":
            label = "Strict" if self.release == "strict" else "Research-audited"
            if not qa or not qa.reviewed_cards or qa.min_alpha_top5 < 0.8:
                raise ValueError(f"{label} publication requires an independently reviewed QA plan")
            queries = qa.alpha_queries
            if (
                len(queries) < 20
                or {q.factor_family for q in queries} != {family.value for family in FactorFamily}
                or {q.language for q in queries} != {"zh", "en"}
                or not {"negation", "formula"} <= {q.slice for q in queries}
                or not {Transferability.DIRECT, Transferability.PROXYABLE}
                <= {q.transferability for q in queries}
            ):
                raise ValueError(
                    f"{label} alpha QA must cover both languages, tiers, and all families"
                )
            if "vision_ocr" in paths.values() and not any(q.slice == "ocr" for q in queries):
                raise ValueError(f"{label} alpha QA is missing an OCR retrieval slice")
        if qa:
            for query in qa.alpha_queries:
                if not set(query.want_sources) <= paths.keys():
                    raise ValueError("Acceptance query references a source outside the plan")
                if query.slice in {"negation", "formula"} and not query.want_chunk_ids:
                    raise ValueError("Negation/formula acceptance requires reviewed chunk IDs")
                if query.slice == "ocr" and any(
                    paths[src] != "vision_ocr" for src in query.want_sources
                ):
                    raise ValueError("OCR acceptance must target an OCR source")
        return self


def load_build_plan(path: str | Path) -> BuildPlan:
    plan_path = Path(path).resolve(strict=True)
    plan = BuildPlan.model_validate(yaml.safe_load(plan_path.read_text(encoding="utf-8")))

    def relative(value: str) -> str:
        return str((plan_path.parent / Path(value).expanduser()).absolute())

    plan.cache_dir = relative(plan.cache_dir)
    plan.remediation.bundle_dir = relative(plan.remediation.bundle_dir)
    if plan.acceptance:
        plan.acceptance.query_model_config = relative(plan.acceptance.query_model_config)
        if plan.acceptance.reviewed_cards:
            plan.acceptance.reviewed_cards = relative(plan.acceptance.reviewed_cards)
        if plan.acceptance.evidence_manifest_path:
            plan.acceptance.evidence_manifest_path = relative(
                plan.acceptance.evidence_manifest_path
            )
    return plan
