"""Evidence-gated, bilingual mechanism templates for a private offline build."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from bookalpha.schemas.common import AVAILABLE_FIELDS, FactorFamily, Transferability

from .local_tags_v2 import extract_local_v2
from .local_tags_v3 import extract_local_v3, guard_legacy_inputs
from .providers import _FORMULA, Annotation, UnsafeAnnotation, validate_annotation

RULE_VERSION = "local_rules_v1"


class NoMechanism(ValueError):
    """The passage did not provide sufficient directional financial evidence."""


@dataclass(frozen=True)
class Rule:
    name: str
    family: FactorFamily
    subject: str
    relation: str
    fields: tuple[str, ...]
    en: str
    zh: str
    proxy_en: str = ""
    proxy_zh: str = ""


RULES = (
    Rule(
        "price_continuation",
        FactorFamily.MOMENTUM,
        r"\bmomentum\b|\bpast (?:returns?|winners?)\b|动量|过去收益|前期赢家",
        r"\bcontinu\w*\b|\bpersist\w*\b|\boutperform\w*\b|延续|持续|继续上涨|继续跑赢",
        ("close",),
        "Use relative recent performance to test whether price trends carry forward.",
        "以近期相对强弱衡量趋势是否延续。",
    ),
    Rule(
        "price_reversal",
        FactorFamily.REVERSAL,
        r"\breversal\b|\boverreact\w*\b|\bpast losers\b|反转|过度反应|前期输家",
        r"rebound|revert|mean[- ]reversion|correct|bounce|反弹|回归|修正|反向",
        ("close",),
        "Use prior price pressure to test whether later returns offset earlier moves.",
        "用已有价格冲击检验其后收益是否抵消前期波动。",
    ),
    Rule(
        "spread_friction",
        FactorFamily.LIQUIDITY,
        r"bid[- ]ask|\bspreads?\b|买卖价差|报价价差",
        r"cost|friction|illiquid|price impact|成本|摩擦|不流动|冲击",
        ("bid", "ask"),
        "Wider quoting gaps reflect trading friction and can erode net returns.",
        "较宽的报价间隔反映更高的成交摩擦，可能侵蚀净收益。",
        "Builder inference: use daily price movement relative to traded value as an "
        "imperfect measure of liquidity friction, not as a quoted spread.",
        "构建者推断：用单位成交额对应的日内价格变动近似成交摩擦，而非直接测量报价价差。",
    ),
    Rule(
        "dollar_liquidity",
        FactorFamily.LIQUIDITY,
        r"turnover|dollar volume|traded value|成交额|换手率",
        r"\bliquid\w*\b|price impact|流动性|价格冲击",
        ("amount", "turnover"),
        "Use trading activity to distinguish securities with weaker capacity to absorb orders.",
        "用成交活跃程度区分吸收买卖委托能力较弱的标的。",
    ),
    Rule(
        "volume_confirmation",
        FactorFamily.VOLUME_PRICE,
        r"\bvolumes?\b|成交量|量价",
        r"confirm|strengthen|accompan|diverg|验证|确认|背离|伴随",
        ("volume", "close"),
        "Compare changes in trading activity with the price move to assess its participation.",
        "对照交易活跃度与价格变动，以判断价格走势是否有成交参与支撑。",
    ),
    Rule(
        "asymmetric_tails",
        FactorFamily.HIGHER_MOMENT,
        r"skewness|kurtosis|return tails?|偏度|峰度|收益.*尾部",
        r"asymmetr|tail|extreme|lottery|非对称|尾部|极端|彩票",
        ("close",),
        "Assess asymmetry or tail concentration in realized returns beyond their variance.",
        "从已实现收益中辨别方差无法表达的分布不对称或尾部集中。",
    ),
    Rule(
        "dispersion_risk",
        FactorFamily.VOLATILITY,
        r"volatility|variance of returns|波动率|收益方差",
        r"\brisk\b|uncertainty|dispersion|predict|风险|不确定性|离散|预测",
        ("close",),
        "Measure realized dispersion to test whether unusually variable prices signal risk.",
        "利用已实现价格离散程度检验异常波动能否表征风险。",
    ),
    Rule(
        "daily_trading_constraint",
        FactorFamily.STRUCTURE,
        r"price limits?|limit up|limit down|trading suspensions?|涨跌停|涨跌幅限制|停牌",
        r"delay|restrict|constrain|liquid|impend|impede|延迟|限制|约束|流动性|阻碍",
        ("is_limit_up", "is_limit_down", "is_suspended"),
        "Tradability constraints can defer adjustment and make observed prices stale.",
        "可交易性受限可能推迟价格调整，使已见报价不能及时反映信息。",
    ),
    Rule(
        "fundamental_reporting",
        FactorFamily.STRUCTURE,
        r"accruals|earnings announcement|会计应计|财报公告|盈余公告",
        r"mispric|predict|inform|反应|误价|预测|信息",
        ("point_in_time_financial_statements",),
        "Reported fundamentals can affect subsequent repricing, but require dated disclosures.",
        "披露的基本面信息可能影响后续重新定价，但依赖有明确时点的公告数据。",
    ),
    Rule(
        "industry_exposure",
        FactorFamily.RISK_CONTROL,
        r"industry exposure|sector exposure|行业敞口|行业暴露",
        r"neutral|hedge|concentrat|control|中性|对冲|集中|控制",
        ("industry", "close"),
        "Control common industry exposures to separate stock-specific variation from sector bets.",
        "约束共同的行业敞口，以区分个股差异与行业方向性押注。",
    ),
)

_MARKET = re.compile(
    r"stock|securit|trading|equit|returns?|prices?|market|portfolio|资产|股票|收益|价格|市场|交易|组合",
    re.I,
)
_NEGATION = re.compile(
    r"\b(?:not|never|fails? to|lack\w*|no (?:evidence|relationship)|insignificant)\b"
    r"|没有|未能|不显著|不存在|并不|不能|失效",
    re.I,
)
_NOISE = re.compile(
    r"^\s*(?:[#<]|(?:\[?\d+\]?|note|footnote|注)\s*[:：]|copyright|"
    r"table of contents|目录|(?:def|import|class|SELECT)\s+|.*\.{3,}|.*\|.*)",
    re.I,
)
_REGIMES = (
    (r"\bin (?:bear|down) markets?\b|熊市中|在熊市", "In declining markets", "下跌市场"),
    (r"\bin volatile markets?\b|高波动市场中|在高波动", "In volatile markets", "高波动市场"),
)


def _prose(text: str) -> list[tuple[int, str]]:
    eligible = []
    # Keep original offsets while joining the short lines of a PDF paragraph.
    for block in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):
        lines = [
            (" " * len(line) if _NOISE.match(line) or _FORMULA.search(line) else line)
            for line in block[0].split("\n")
        ]
        paragraph = " ".join(lines)
        for sentence in re.finditer(r"[^。！？!?\n]+?(?:[。！？!?]|\.(?=\s|$)|$)", paragraph):
            if sentence[0].strip():
                eligible.append((block.start() + sentence.start(), sentence[0]))
    return eligible


def annotate_local(
    text: str,
    source: dict[str, Any],
    rules: tuple[Rule, ...] = RULES,
    *,
    audit: dict[str, Any] | None = None,
) -> Annotation:
    """Discard missing/ambiguous evidence rather than manufacture an alpha mechanism."""
    from .parsing import BLOCK

    formula_blocks = [block for block in BLOCK.finditer(text) if _FORMULA.search(block[0])]
    formula_list = sum(len(block[0]) for block in formula_blocks) * 2 > len(text)
    # Blank fenced code/table blocks so their content cannot become mechanism evidence.
    filtered = BLOCK.sub(
        lambda m: (
            re.sub(r"[^\n]", " ", m[0])
            if m["fence"] or m[0].lstrip().startswith("<table")
            else m[0]
        ),
        text,
    )
    for offset, sentence in _prose(filtered):
        if not _MARKET.search(sentence):
            continue
        matching = [
            rule
            for rule in rules
            if re.search(rule.subject, sentence, re.I) and re.search(rule.relation, sentence, re.I)
        ]
        if len(matching) != 1:
            continue
        rule = matching[0]
        chinese = bool(re.search(r"[\u3400-\u9fff]", sentence))
        proxy = rule.proxy_zh if chinese else rule.proxy_en
        missing = sorted(set(rule.fields).difference(AVAILABLE_FIELDS))
        negated = bool(_NEGATION.search(sentence))
        if negated:
            summary = (
                "该段对这一交易机制提出反证或条件限制，不能直接作为方向性信号。"
                if chinese
                else "The passage qualifies or disputes this trading mechanism; it is not a signal."
            )
        else:
            summary = rule.zh if chinese else rule.en
        tier = (
            Transferability.NON_TRANSFERABLE
            if negated or (missing and not proxy)
            else Transferability.PROXYABLE
            if missing
            else Transferability.DIRECT
        )
        if audit is not None:
            audit.update(rule_id=rule.name, match_offset=offset, match_length=len(sentence))
        return validate_annotation(
            Annotation(
                factor_family=rule.family,
                transferability=tier,
                required_fields=list(rule.fields),
                unimplementable_fields=missing,
                proxy_hints=[proxy] if tier == Transferability.PROXYABLE else [],
                decay_symptoms=[],
                has_formula=bool(formula_blocks),
                is_formula_list=formula_list,
                mechanism_summary=summary,
                applicable_regimes=[
                    zh if chinese else en
                    for pattern, en, zh in _REGIMES
                    if not negated and re.search(pattern, sentence)
                ],
                failure_modes=[
                    "方向关系未得到支持。"
                    if chinese
                    else "Directional relationship not established."
                ]
                if negated
                else [],
            ),
            source_text=text,
        )
    identity = source.get("source_path", source.get("book", "unknown"))
    raise NoMechanism(f"No unambiguous mechanism evidence in {identity}")


def annotate_local_v2(
    text: str, source: dict[str, Any], *, audit: dict[str, Any] | None = None
) -> Annotation:
    """Distill one locally evidenced argument, or quarantine the original chunk."""
    if (annotation := extract_local_v2(text, source, audit)) is not None:
        return annotation
    raise NoMechanism("No eligible mechanism in the chunk")


def annotate_local_v3(
    text: str, source: dict[str, Any], *, audit: dict[str, Any] | None = None
) -> Annotation:
    """Prefer established frames, then compose a card from bounded bilingual evidence."""
    evidence: dict[str, Any] = {}
    try:
        prior = extract_local_v2(text, source, evidence)
    except UnsafeAnnotation:
        if evidence.get("reject_reason") == "unsafe_source_label":
            if audit is not None:
                audit.update(evidence)
            raise
        prior = None
    if prior is not None:
        prior = guard_legacy_inputs(prior, text, source, evidence)
        if audit is not None:
            audit.update(evidence, extractor="v2_frame")
        return prior
    if (annotation := extract_local_v3(text, source, audit)) is not None:
        return annotation
    if audit is not None:
        audit["reject_reason"] = evidence.get("reject_reason", "insufficient_argument")
    raise NoMechanism("No eligible mechanism in the chunk")
