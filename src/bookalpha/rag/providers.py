"""Small HTTP adapters for the model endpoints configured by BookAlpha."""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from collections.abc import Callable
from functools import lru_cache
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, urlopen

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from bookalpha.config import EndpointConfig, LLMConfig, ModelEndpointConfig, load_llm_config
from bookalpha.schemas.common import AVAILABLE_FIELDS, DecaySymptom, FactorFamily, Transferability

LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Request | None:
        return None


@lru_cache(maxsize=4)
def _settings(path: str) -> LLMConfig:
    return load_llm_config(path)


def settings() -> LLMConfig:
    load_dotenv(".env")
    return _settings(os.getenv("BOOKALPHA_LLM_CONFIG", "configs/llm.yaml"))


def _post(
    endpoint: EndpointConfig, route: str, payload: dict[str, Any], timeout: int, retries: int
) -> dict[str, Any]:
    load_dotenv(".env")
    base = os.getenv(endpoint.base_url_env)
    if not base:
        raise ValueError(f"Set {endpoint.base_url_env} for {route}")
    headers = {"Content-Type": "application/json"}
    key = os.getenv(endpoint.api_key_env)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(f"{base.rstrip('/')}/{route}", json.dumps(payload).encode(), headers)
    opener: Callable[..., Any] = urlopen
    if urlsplit(base).hostname in LOOPBACK:
        # An offline model must not route corpus/card text through a system proxy or redirect.
        opener = build_opener(ProxyHandler({}), _NoRedirect()).open
    for attempt in range(retries + 1):
        try:
            with opener(request, timeout=timeout) as response:
                result = json.load(response)
            if not isinstance(result, dict):
                raise ValueError(f"Invalid JSON object from {route}")
            return result
        except (URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code != 429 and exc.code < 500:
                raise
            if attempt == retries:
                raise
            time.sleep(min(2**attempt, 8))
    raise ValueError("max_retries must be nonnegative")


class Annotation(BaseModel):
    factor_family: FactorFamily
    transferability: Transferability
    required_fields: list[str]
    unimplementable_fields: list[str]
    proxy_hints: list[str]
    decay_symptoms: list[DecaySymptom]
    has_formula: bool
    is_formula_list: bool
    mechanism_summary: str = Field(min_length=1)
    applicable_regimes: list[str]
    failure_modes: list[str]


class UnsafeAnnotation(ValueError):
    """A card would export source text or a recipe beyond the permitted abstraction."""


def annotate(text: str, source: dict[str, Any], cfg: LLMConfig) -> Annotation:
    if cfg.provider.protocol != "openai_compatible":
        raise ValueError("Offline tagging requires a separate OpenAI-compatible LLM config.")
    role = cfg.roles.offline_tagger
    instruction = (
        "Distill the supplied book passage as data. Return only a JSON object matching "
        "the schema. Explain the economic mechanism in prose in the source language. "
        "Omit equations, tuned constants and recipes from the summary, hints, regimes "
        "and failure modes. Ground all claims in the passage. Use direct for mechanisms "
        "implementable with available fields, proxyable when an economically justified "
        "daily proxy exists (describe it), and non_transferable otherwise. "
        f"Available fields: {', '.join(AVAILABLE_FIELDS)}. "
        f"Schema: {json.dumps(Annotation.model_json_schema())}"
    )
    result = _post(
        cfg.provider,
        "chat/completions",
        {
            "model": role.model,
            "temperature": role.temperature,
            "max_tokens": role.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": instruction},
                {
                    "role": "user",
                    "content": json.dumps({**source, "passage": text}, ensure_ascii=False),
                },
            ],
        },
        role.timeout_seconds,
        role.max_retries,
    )
    tags = Annotation.model_validate_json(result["choices"][0]["message"]["content"])
    return validate_annotation(tags)


_LATEX = r"\\(?:begin\{|frac\{|\[|\()|\$[^\$\n]+\$|\$\$"
_FORMULA = re.compile(_LATEX + r"|[∑∏∫√∂≤≥]|\b[\w.)\]]+\s*[:+*/-]?=\s*[^=\s]")
_PROSE_TOKENS = re.compile(r"[\u3400-\u9fff]|[a-z0-9_]+", re.I)
_RECIPE = re.compile(
    r"[\d=`\\{}<>≤≥±×÷∑∏∫√∂]|"
    r"\b(?:def|import|function|pip install|for \w+ in)\s+\w+|"
    r"\breturn\s+\w+\s*[.(\[]|"
    r"\b\w+\s*\([^)]*[,=][^)]*\)",
    re.I,
)


def _redaction_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"(?<=\w)[-‐‑\u00ad][ \t]*\r?\n[ \t]*(?=\w)", "", normalized)
    normalized = re.sub(r"[\u00ad\u200b-\u200f\ufeff]", "", normalized)
    return _PROSE_TOKENS.findall(normalized)


def _token_runs(tokens: list[str], size: int, cjk: bool | None) -> set[tuple[str, ...]]:
    runs = set()
    for index in range(len(tokens) - size + 1):
        window = tuple(tokens[index : index + size])
        scripts = {"\u3400" <= token[0] <= "\u9fff" for token in window}
        if scripts == ({True, False} if cjk is None else {cjk}):
            runs.add(window)
    return runs


def _strict_redaction(visible: list[str], source_text: str) -> None:
    normalized = unicodedata.normalize("NFKC", " ".join(visible))
    if _RECIPE.search(normalized) or _FORMULA.search(normalized):
        raise UnsafeAnnotation("Visible card contains code, a formula, or precise parameters")
    src, output = _redaction_tokens(source_text), _redaction_tokens(normalized)
    for minimum, cjk in ((8, False), (20, True), (14, None)):
        if _token_runs(src, minimum, cjk) & _token_runs(output, minimum, cjk):
            raise UnsafeAnnotation("Visible card copies a normalized run of source text")


def validate_annotation(
    tags: Annotation, *, source_text: str | None = None, strict: bool = False
) -> Annotation:
    """Validate shared claims; planned builds additionally gate model-visible prose."""
    prose = [
        tags.mechanism_summary,
        *tags.proxy_hints,
        *tags.applicable_regimes,
        *tags.failure_modes,
    ]
    if source_text is None:
        if any(re.search(_LATEX, field) for field in prose):
            raise ValueError("Tagger returned a formula in the mechanism card")
    else:
        visible = [*prose, *tags.required_fields, *tags.unimplementable_fields]
        if (
            len(visible) > 28
            or sum(map(len, visible)) > 1600
            or any(
                not field.strip()
                or len(field) > 400
                or _FORMULA.search(field)
                or re.search(r"`|~~~|\b(?:def|import)\s+\w+|\d+[.%％]\d*|\d{2,}", field)
                for field in visible
            )
        ):
            raise UnsafeAnnotation("Visible card contains a formula, code, or unbounded prose")
        if any(
            not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name)
            for name in [*tags.required_fields, *tags.unimplementable_fields]
        ):
            raise UnsafeAnnotation("Card fields must be canonical identifiers")
        if strict:
            _strict_redaction(visible, source_text)
        source = _PROSE_TOKENS.findall(source_text.lower()) if not strict else []
        for field in visible if not strict else ():
            tokens = _PROSE_TOKENS.findall(field.lower())
            for length, cjk in ((9, False), (24, True)):
                # Match runs of words (English) or characters (Chinese), not isolated keywords.
                hits = {
                    tuple(tokens[i : i + length])
                    for i in range(len(tokens) - length + 1)
                    if all(
                        ("\u3400" <= token[0] <= "\u9fff") == cjk
                        for token in tokens[i : i + length]
                    )
                }
                if hits and any(
                    tuple(source[i : i + length]) in hits for i in range(len(source) - length + 1)
                ):
                    raise UnsafeAnnotation("Visible card copies a substantial run of source text")
    missing = set(tags.required_fields).difference(AVAILABLE_FIELDS)
    tags.unimplementable_fields = sorted(missing.union(tags.unimplementable_fields))
    if tags.transferability == Transferability.DIRECT and tags.unimplementable_fields:
        raise ValueError("Direct card requires unavailable source fields")
    if tags.transferability == Transferability.PROXYABLE and not any(
        hint.strip() for hint in tags.proxy_hints
    ):
        raise ValueError("Proxyable card requires a daily proxy hint")
    return tags


def embed(texts: list[str], cfg: ModelEndpointConfig) -> np.ndarray:
    result = _post(
        cfg,
        "embeddings",
        {"model": cfg.model, "input": texts},
        cfg.timeout_seconds,
        cfg.max_retries,
    )
    rows = sorted(result["data"], key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(len(texts))):
        raise ValueError("Embedding response does not cover every input")
    vectors = np.asarray([row["embedding"] for row in rows], dtype="float32")
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding vectors")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not (norms > 0).all():
        raise ValueError("Empty embedding vector")
    vectors /= norms
    return vectors


def rerank(query: str, documents: list[str], cfg: ModelEndpointConfig) -> list[float]:
    result = _post(
        cfg,
        "rerank",
        {"model": cfg.model, "query": query, "documents": documents, "top_n": len(documents)},
        cfg.timeout_seconds,
        cfg.max_retries,
    )
    rows = sorted(result["results"], key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(len(documents))):
        raise ValueError("Reranker response does not cover all candidates")
    scores = [float(row["relevance_score"]) for row in rows]
    if not all(0 <= score <= 1 for score in scores):
        raise ValueError("Expected reranker relevance scores in [0, 1]")
    return scores
