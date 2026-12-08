"""The versioned prompts track the public role, schema, and operator contracts."""

import re
import subprocess
import sys
from collections.abc import Iterable
from inspect import signature
from typing import get_args

import pytest

from bookalpha.agents.prompts import SUPPORTED_ROLES, SUPPORTED_VERSIONS, get_role_prompt
from bookalpha.sandbox import check_factor_ast, quant_ops
from bookalpha.schemas.common import (
    AUXILIARY_FIELDS,
    AVAILABLE_FIELDS,
    AgentDecision,
    CriticDecision,
    DecaySymptom,
    DerivationType,
    FactorFamily,
    RejectReasonCategory,
)
from bookalpha.schemas.evolution import (
    CreativeExtension,
    CriticReview,
    HypothesisSpec,
    RevisionExtension,
    RevisionPlan,
    SourceClaim,
)


def _assert_identifiers(prompt: str, identifiers: Iterable[str]) -> None:
    missing = {identifier for identifier in identifiers if f"`{identifier}`" not in prompt}
    assert not missing, f"Missing prompt identifiers: {sorted(missing)}"


@pytest.mark.parametrize("role", ["researcher", "critic", "coder", "diagnostician"])
def test_get_role_prompt_loads_chinese_instructions_with_english_role_name(role: str) -> None:
    prompt = get_role_prompt(role, version="v1")

    assert prompt.strip()
    assert re.search(r"[\u4e00-\u9fff]", prompt)
    assert role.title() in prompt
    assert get_role_prompt(role) == prompt


def test_get_role_prompt_normalizes_role_and_version() -> None:
    assert get_role_prompt("  CoDeR  ", version=" V1\n") == get_role_prompt("coder")


@pytest.mark.parametrize("role", ["researcher", "critic", "coder"])
def test_prompt_lists_exact_available_fields(role: str) -> None:
    prompt = get_role_prompt(role)
    whitelist = next(
        (line for line in prompt.splitlines() if line.startswith("- `AVAILABLE_FIELDS`")),
        "",
    )
    fields = re.findall(r"`([^`]+)`", whitelist)[1:]
    assert set(fields) == set(AVAILABLE_FIELDS)


@pytest.mark.parametrize("operator", [*quant_ops.TS_OPERATORS, *quant_ops.CS_OPERATORS])
def test_coder_prompt_lists_exact_operator_signature(operator: str) -> None:
    # inspect.signature displays postponed annotations as quoted strings.
    operator_signature = str(signature(getattr(quant_ops, operator))).replace("'", "")

    assert f"`{operator}{operator_signature}`" in get_role_prompt("coder")


def test_coder_prompt_specifies_entry_point_and_causality() -> None:
    prompt = get_role_prompt("coder")

    _assert_identifiers(
        prompt,
        (
            "def compute_factor(df: pd.DataFrame) -> pd.Series:",
            "MultiIndex(datetime, instrument)",
            "df.index",
            "bookalpha.sandbox.quant_ops",
            ".shift(-k)",
            *AUXILIARY_FIELDS,
        ),
    )


def test_coder_prompt_example_and_observation_clock() -> None:
    prompt = get_role_prompt("coder")
    fence = "```"
    (example,) = re.findall(rf"^{fence}python\n(.*?)^{fence}$", prompt, flags=re.M | re.S)
    ast = check_factor_ast(example)
    assert ast.passed, ast.violations
    assert 'groupby([day, g]).transform("count")' in example
    assert "fillna(False)" in example and "按证券已有的观测行计数" in prompt
    assert "不跳过停牌行" in prompt
    _assert_identifiers(
        prompt,
        (
            "df[[...]]",
            "df[mask]",
            "loc",
            "iloc",
            "sort_index",
            "reindex",
            "unstack",
            "dropna",
            "eq",
            "np.full",
            "for",
            "while",
            "DictComp",
            "len(df)",
            "ts_delta(ts_trading_day_index(v), 1) == 1",
            "cs_median",
            "cs_group_median",
            "raise NotImplementedError",
            ".ngroup()",
            ".cat",
            "pd.factorize",
        ),
    )


@pytest.mark.parametrize("role", ["researcher", "critic", "diagnostician"])
def test_proposal_roles_screen_for_implementable_daily_signals(role: str) -> None:
    prompt = get_role_prompt(role)
    assert "`quant_ops`" in prompt and "70%" in prompt and "1e-8" in prompt
    if role == "researcher":
        assert "保留原书的主体、频率、条件和限定词" in prompt
    if role == "critic":
        assert "用 `logic_flaw` 建议" in prompt and "确缺字段才用 `data_unavailable`" in prompt


@pytest.mark.parametrize("role", ["researcher", "critic", "diagnostician"])
def test_proposal_roles_use_the_same_observation_clock(role: str) -> None:
    prompt = get_role_prompt(role)
    _assert_identifiers(
        prompt, ("ts_delay", "ts_mean", "ts_trading_day_index(s)", "cs_median", "cs_group_median")
    )
    assert "个股观测行时钟" in prompt and "单步市场日邻接掩码" in prompt
    assert "市场日指面板实际出现的日期" in prompt
    assert "不要" in prompt and "按完整交易所日历补齐缺失行后的严格日历多日窗口" in prompt


def test_researcher_prompt_matches_hypothesis_schema() -> None:
    prompt = get_role_prompt("researcher")

    _assert_identifiers(
        prompt,
        (
            "HypothesisSpec",
            "SourceClaim",
            "CreativeExtension",
            *HypothesisSpec.model_fields,
            *SourceClaim.model_fields,
            *CreativeExtension.model_fields,
            *(family.value for family in FactorFamily),
            *(derivation.value for derivation in DerivationType),
            "single_source",
            "search_alpha_ideas",
            'view="mechanism_card"',
            "search_remediation",
            "no_rag",
            'derivation_type="first_principles"',
            "source_claim=[]",
            *AUXILIARY_FIELDS,
        ),
    )


def test_critic_prompt_matches_review_schema() -> None:
    _assert_identifiers(
        get_role_prompt("critic"),
        (
            "CriticReview",
            "CriticDecision",
            "RejectReasonCategory",
            *CriticReview.model_fields,
            *(decision.value for decision in CriticDecision),
            *(reason.value for reason in RejectReasonCategory),
            "source_claim",
            "creative_extension",
            'derivation_type == "first_principles"',
            "no_rag",
        ),
    )


def test_diagnostician_prompt_matches_revision_schema() -> None:
    derivation_types = get_args(RevisionPlan.model_fields["derivation_type"].annotation)

    _assert_identifiers(
        get_role_prompt("diagnostician"),
        (
            "RevisionPlan",
            "RevisionExtension",
            "AgentDecision",
            "DecaySymptom",
            *RevisionPlan.model_fields,
            *RevisionExtension.model_fields,
            *SourceClaim.model_fields,
            *(decision.value for decision in AgentDecision),
            *(symptom.value for symptom in DecaySymptom),
            *(derivation.value for derivation in derivation_types),
            "gate.passed == False",
            "no_diagnosis",
            "search_remediation",
            "search_alpha_ideas",
            "param_tweaking",
            'decision == "REFINE"',
        ),
    )


@pytest.mark.parametrize("role", ["unknown", "../researcher", "v1/coder", "", "..\\coder"])
def test_get_role_prompt_rejects_invalid_role(role: str) -> None:
    with pytest.raises(ValueError, match=f"Unsupported role {re.escape(repr(role))}") as exc:
        get_role_prompt(role)

    assert ", ".join(SUPPORTED_ROLES) in str(exc.value)


@pytest.mark.parametrize("version", ["v2", "../v1", "v1/../v1", "", "..\\v1"])
def test_get_role_prompt_rejects_invalid_version(version: str) -> None:
    with pytest.raises(ValueError, match=f"Unsupported version {re.escape(repr(version))}") as exc:
        get_role_prompt("researcher", version=version)

    assert ", ".join(SUPPORTED_VERSIONS) in str(exc.value)


def test_prompt_import_does_not_load_optional_agent_dependencies() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

import bookalpha.agents.prompts

heavy_modules = {"openai", "httpx", "tenacity", "langgraph", "langchain_core"}
loaded = heavy_modules & {name.partition(".")[0] for name in sys.modules}
assert not loaded, f"Heavy dependencies loaded: {sorted(loaded)}"
""",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
