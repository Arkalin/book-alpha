"""Bind bilingual concept, predicate and outcome spans when v2 has no frame."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bookalpha.schemas.common import AVAILABLE_FIELDS, FactorFamily, Transferability

from . import local_tag_v3_lexicon as lex
from .local_tag_lexicon import Use
from .local_tags_v2 import (
    _CAPTION,
    _CARRY,
    _FORMULA,
    _HAN,
    _LOOKAHEAD_INPUT,
    RULESET_SHA256,
    Normalized,
    Statement,
    _normalize,
    _statements,
)
from .providers import Annotation, UnsafeAnnotation, validate_annotation

VERSION_V3 = "local_rules_v3.1"
RULESET_V3_SHA256 = hashlib.sha256(
    RULESET_SHA256.encode()
    + Path(__file__).read_bytes()
    + Path(lex.__file__).read_bytes()
    + Path(__file__).with_name("local_tags.py").read_bytes()
).hexdigest()


@dataclass(frozen=True)
class Predicate:
    use: Use
    pattern: str
    en: str
    zh: str
    strength: int


def p(use: Use, en_re: str, zh_re: str, en: str, zh: str, strength: int = 3) -> Predicate:
    return Predicate(use, rf"\b(?:{en_re})\b|(?:{zh_re})", en, zh, strength)


_PREDICATES = {
    "prevent": p(
        "validation",
        r"guards? against|protects? against|prevents?|avoids?|corrects? for|"
        r"adjusts? for|filters? out",
        "避免|防止|防范|纠正|防范于",
        "{s} is used to guard against {o}.",
        "采用{s}，以防出现{o}。",
    ),
    "absent": p(
        "validation",
        r"fail(?:s|ed)? to (?:explain|improve)|"
        r"has no effect on|is not related to|do not affect|"
        r"(?:is|was) unrelated to|provides? no evidence of|"
        r"(?:does|do) not (?:represent|reflect|capture)|"
        r"(?:fails? to|cannot) (?:identify|capture|explain)",
        "不能解释|不能改善|没有影响|无显著影响|不存在相关性|并不影响",
        "The text does not establish an effect of {s} on {o}.",
        "文中未支持{s}对{o}具有作用。",
        5,
    ),
    "forecast_failed": p(
        "validation",
        r"(?:fail(?:s|ed)? to|cannot|can not|does not|did not) (?:predict|forecast|anticipate)",
        "不能预测|无法预测|未能预测",
        "Do not rely on {s} to forecast {o}.",
        "不宜依赖{s}来预测{o}。",
        5,
    ),
    "omit": p(
        "validation",
        r"(?:does|do|did) not (?:include|account for|consider|measure)|"
        r"omits?|ignores?|excludes?|leaves? out",
        "没有纳入|没有考虑|并不衡量|不包含|未计入|忽略了|忽略",
        "{s} omits this dimension: {o}.",
        "{s}没有体现{o}，需另行核查。",
        5,
    ),
    "outperform": p(
        "measurement",
        r"outperform(?:s|ed|ing)?|beat(?:s|ing)?|perform(?:s|ed)? better than",
        "跑赢|优于|战胜",
        "{s} is reported to outperform {o}.",
        "文中报告{s}的回报高于{o}。",
        5,
    ),
    "positive": p(
        "signal",
        r"positively (?:relat\w*|associat\w*|correlat\w*)(?: with| to)?|"
        r"(?:has|have) (?:a )?positive (?:relation|effect|impact|correlation) (?:with|on)|"
        r"(?:leads? to|produces?|yields?|achieves?|generates?) (?:a )?(?:higher|greater|better)",
        "显著正相关|正相关|正向影响|正向预测|带来(?:了)?更高|对应更高",
        "Higher {o} accompanies {s} in the stated comparison.",
        "在所述比较中，{s}对应更高的{o}。",
        5,
    ),
    "negative": p(
        "signal",
        r"negatively (?:relat\w*|associat\w*|correlat\w*)(?: with| to)?|"
        r"(?:has|have) (?:a )?negative (?:relation|effect|impact|correlation) (?:with|on)|"
        r"(?:leads? to|produces?|yields?|generates?) (?:a )?(?:lower|smaller|worse)",
        "显著负相关|负相关|负向影响|负向预测|带来(?:了)?更低|对应更低",
        "Lower {o} accompanies {s} in the stated comparison.",
        "在所述比较中，{s}对应更低的{o}。",
        5,
    ),
    "raises": p(
        "signal",
        r"increas(?:e|es|ed)|rais(?:e|es|ed)|"
        r"amplif(?:y|ies|ied)|exacerbat(?:e|es|ed)|boost(?:s|ed)?|inflate[sd]?",
        "提高|增加|加大|放大|加剧|抬高",
        "{s} can raise {o}.",
        "{s}可能抬高{o}。",
        4,
    ),
    "reduces": p(
        "risk_control",
        r"reduc(?:e|es|ed)|decreas(?:e|es|ed)|lower(?:s|ed)?|"
        r"dampen(?:s|ed)?|suppress(?:es|ed)?|erod(?:e|es|ed)|mitigat(?:e|es|ed)",
        "减少|降低|削弱|抑制|减弱|缓解|侵蚀",
        "{s} can lower {o}.",
        "{s}可能压低{o}。",
        4,
    ),
    "delay": p(
        "measurement",
        r"delay(?:s|ed|ing)|lags? behind|slows? down|impedes?",
        "延迟|延缓|滞后于|阻碍",
        "{s} delays or impedes {o}.",
        "{s}会延缓或阻碍{o}。",
        4,
    ),
    "predict": p(
        "signal",
        r"predict(?:s|ed|ing)?|anticipat(?:e|es|ed|ing)|"
        r"forecast(?:s|ed|ing)?|(?:an? )?(?:leading|early) (?:indicator|warning) (?:of|for)|"
        r"warns? (?:of|about)|precedes?|"
        r"signal(?:s|ed|ing) (?:an?|the|future|subsequent|higher|lower)",
        "预测|预示|领先于|预警",
        "Assess {s} for advance information about {o}.",
        "检验{s}能否为{o}提供先行信息。",
        5,
    ),
    "estimate": p(
        "measurement",
        r"gaug(?:e|es|ed|ing)|(?:a |the )?(?:measure|proxy|indicator) (?:of|for)|"
        r"measur(?:e|es|ed|ing)|estimat(?:e|es|ed|ing)|"
        r"quantif(?:y|ies|ied|ying)|captur(?:e|es|ed|ing)|reflect(?:s|ed)?|"
        r"prox(?:y|ies) for",
        "衡量|度量|估计|刻画|量化|代理|表征|反映",
        "Use {s} to gauge {o}.",
        "可用{s}估量{o}。",
        4,
    ),
    "explains": p(
        "measurement",
        r"explain(?:s|ed|ing)?|accounts? for|drives?|"
        r"affect(?:s|ed|ing)?|influenc(?:e|es|ed|ing)|determines?|results? in|leads? to",
        "解释|导致|影响|决定|造成",
        "The passage links {s} to changes in {o}.",
        "文中把{o}的变化与{s}联系起来。",
    ),
    "correlates": p(
        "measurement",
        r"(?:is |are |was |were )?(?:correlat\w*|associat\w*|"
        r"related|link(?:ed)?|co[- ]mov\w*|coincid\w*) (?:with|to)|accompani(?:es|ed by)",
        "相关|联动|联系|伴随",
        "The passage associates {s} with {o}, without establishing causation.",
        "文中联系了{s}与{o}，不据此确定因果。",
    ),
    "compare": p(
        "measurement",
        r"compar(?:e|es|ed|ing) (?:the |their )?|"
        r"distinguish(?:es|ed|ing)? (?:between )?",
        "比较|对比|区别|区分",
        "Compare {o} across the stated distinction in {s}.",
        "比较按{s}区分的{o}。",
    ),
    "improves": p(
        "validation",
        r"improv(?:e|es|ed|ing)|enhanc(?:e|es|ed|ing)|"
        r"outperform(?:s|ed|ing)? in|increas(?:e|es|ed|ing) the accuracy of",
        "改善|提高了|提升|增进",
        "The proposed role of {s} is to improve {o}.",
        "{s}用于改善{o}。",
        4,
    ),
    "control": p(
        "risk_control",
        r"control(?:s|led|ling)? (?:for )?|limit(?:s|ed|ing)|"
        r"constrain(?:s|ed|ing)?|neutraliz(?:e|es|ed|ing)|hedg(?:e|es|ed|ing)",
        "控制|限制了|约束|中和|抵消|对冲",
        "Use {s} to constrain {o}.",
        "以{s}约束{o}。",
        4,
    ),
    "optimize": p(
        "construction",
        r"optimi[sz](?:e|es|ed|ing)|maximi[sz](?:e|es|ed|ing)|"
        r"minimi[sz](?:e|es|ed|ing)",
        "优化|最大化|最小化",
        "Use {s} in selecting allocations against the objective of {o}.",
        "把{o}作为运用{s}选择配置的目标。",
        4,
    ),
    "construct": p(
        "construction",
        r"construct(?:s|ed|ing)?|form(?:s|ed|ing) (?:a|the)|"
        r"generat(?:e|es|ed)|trigger(?:s|ed)?|set(?:s|ting)? (?:the|a)",
        "构造|构建|生成|形成|设定",
        "Use {s} as an input in constructing {o}.",
        "构建{o}时，以{s}为输入。",
        4,
    ),
    "sort": p(
        "construction",
        r"(?:sort|rank|screen|select)(?:s|ed|ing)? (?:stocks?|securities|"
        r"assets?|portfolios?|positions?|candidates?) (?:by|on|using|based on)",
        "排序|分组|筛选",
        "Use {s} to rank candidates when forming {o}.",
        "形成{o}时以{s}为排序依据。",
        5,
    ),
    "test": p(
        "validation",
        r"test(?:s|ed|ing)? (?:for |whether |the )?|"
        r"evaluat(?:e|es|ed|ing)|validat(?:e|es|ed|ing)|assess(?:es|ed|ing)?|"
        r"detect(?:s|ed|ing)?|diagnos(?:e|es|ed|ing)|confirm(?:s|ed|ing)?|"
        r"identif(?:y|ies|ied) (?:whether|the)|checks? for",
        "检验|验证|检测|诊断|评估|确认",
        "Assess {o} rather than assume it when applying {s}.",
        "使用{s}时，对{o}进行验证而非预设结论。",
    ),
    "input": p(
        "construction",
        r"(?:is|are|was|were) (?:based on|calculated from|estimated from|"
        r"constructed from|defined as|computed using)|depends? on|relies? on",
        "基于|依赖于|取决于",
        "In the described method, {s} depends on {o}.",
        "所述方法中的{s}取决于{o}。",
        5,
    ),
    "diagnostic_design": p(
        "validation",
        r"allows? (?:you|us) to (?:conduct|perform|run)|(?:is|are) designed to (?:test|determine)|"
        r"(?:benefits?|purposes?) of",
        "目的在于|用来检验|可用于验证",
        "Use {s} in an evaluation of {o}.",
        "借助{s}检验{o}。",
        4,
    ),
}


def _alternatives(patterns: Iterator[tuple[str, str]]) -> re.Pattern[str]:
    return re.compile("|".join(f"(?P<{key}>{pattern})" for key, pattern in patterns), re.I)


_VERBS = _alternatives((key, value.pattern) for key, value in _PREDICATES.items())
_CONCEPTS = {
    key: (family, value) for family, group in lex.CONCEPTS.items() for key, value in group.items()
}
_TERM_PATTERNS = {key: re.compile(term.pattern, re.I) for key, (_, term) in _CONCEPTS.items()} | {
    key: re.compile(term.pattern, re.I) for key, term in lex.OUTCOMES.items()
}
_METHOD = frozenset(
    key
    for key, (family, term) in _CONCEPTS.items()
    if family == FactorFamily.RISK_CONTROL and term.proxy == "test"
)

_CONDITIONS = {
    "down_market": (r"\bbear markets?\b|下跌市场|熊市", "Declining markets", "下跌市场"),
    "up_market": (r"\bbull markets?\b|上涨市场|牛市", "Rising markets", "上涨市场"),
    "volatile": (
        r"\bhigh[- ]volatility regimes?\b|高波动环境|高波动时期",
        "High dispersion regime",
        "高波动环境",
    ),
    "costs": (
        r"\bafter (?:trading |transaction )?costs\b|计入交易成本后|扣除交易成本后",
        "After execution costs",
        "扣除成交费用后",
    ),
    "short": (r"\b(?:short[- ]term|short[- ]horizon)\b|短期|短周期", "Short horizon", "较短期限"),
    "long": (r"\b(?:long[- ]term|long[- ]horizon)\b|长期|长周期", "Long horizon", "较长期限"),
    "oos": (r"\bout[- ]of[- ]sample\b|样本外", "Held-back observations", "留出的观察值"),
    "published": (
        r"\b(?:following|after) publication\b|公开发表之后",
        "Evaluation after publication",
        "公开发表之后检验",
    ),
    "lookback": (
        r"\blook[- ]back (?:period|window|horizon)\b|回看期|回看窗口|回溯期",
        "Specified historical lookback",
        "指定的历史回看期",
    ),
}
_REGIMES = _alternatives((key, value[0]) for key, value in _CONDITIONS.items())
_DEPENDENCIES = {
    "point_in_time_financial_statements": (
        r"\b(?:balance sheets?|income statements?|accounting data|RO[AE]|"
        r"earnings releases?|fundamental data|book[- ]to[- ]market)\b"
        r"|财报|财务报表|账面市值比|市盈率|财务数据|总资产|基本面信息"
    ),
    "option_quotes": (
        r"\b(?:option quotes?|options? (?:market|prices?|data)|implied volatilit\w*)\b"
        r"|期权|隐含波动"
    ),
    "order_level_events": r"\b(?:level[- ](?:two|ii)|order books?|market depth|order imbalance|"
    r"limit orders?|order flow|trade[- ]by[- ]trade|tick[- ]by[- ]tick)\b|盘口|订单簿|订单流|逐笔",
    "source_intraday_series": r"\b(?:intraday|tick data|\w+[- ]minute (?:bars?|prices?|returns?)|"
    r"hourly (?:prices?|returns?|data)|high[- ]frequency)\b|分钟(?:数据|价格|线|收益)|高频|盘中",
    "investor_cost_basis": r"\b(?:investors?'? (?:cost bas(?:is|es)|purchase prices?)|"
    r"account[- ]level data|investor accounts?)\b|持仓成本|账户成本|账户数据|投资者账户",
    "sentiment_observations": (
        r"\b(?:surveys?|social media|news (?:feeds?|headlines|sentiment))\b|问卷|情绪调查|新闻情绪"
    ),
    "dividend_payments": (
        r"\b(?:cash dividends?|including dividends|dividend yield)\b|分红|现金股利|股息率"
    ),
    "source_external_series": r"\b(?:macroeconomic data|interest rates?|inflation rates?|"
    r"exchange rates?|bond yields?|funding rates?)\b|宏观数据|利率|通胀率|汇率|债券收益率",
}
_REQUIRES = _alternatives(iter(_DEPENDENCIES.items()))
_FUTURE_INPUT = re.compile(
    r"\b(?:by|from|using|based on|with) (?:the )?(?:future|next[- ]day|look[- ]ahead) "
    r"(?:returns?|closes?|prices?|information|observations?|data)\b|"
    r"(?:用|依据|按|根据)(?:未来|次日|事后)(?:收盘价|价格|收益|信息|数据)",
    re.I,
)
_NON_EQUITY = re.compile(
    r"\b(?:forex|currency|currencies|commodity futures|treasury (?:bills|bonds)|"
    r"interest[- ]rate futures|cryptocurrenc\w*)\b|外汇|商品期货|国债|加密货币",
    re.I,
)
_MARKET_CONTEXT = re.compile(
    r"\b(?:stock|shares?|equit\w*|portfolios?|markets?|trading|trad(?:e|er)s?|"
    r"invest\w*|asset|securit\w*|strateg(?:y|ies)|financial|(?:market|stock) index)\b|"
    r"市场|股票|股价|投资|证券|交易|组合|策略|金融|大盘|个股|资产"
    r"|\b(?:stock|asset|portfolio) returns?\b|股票收益|收益率",
    re.I,
)
_METHOD_CONTEXT = re.compile(
    r"\b(?:model|classifier|predictions?|training|testing|sample|features?|"
    r"time[- ]series|labels?|regression|estimat\w*|backtest\w*)\b"
    r"|模型|样本|拟合|特征|估计|训练|时间序列|回测|泄露",
    re.I,
)
_SEGMENTS = re.compile(
    r"[;；]|(?:[,，]\s*)?(?:\b(?:whereas|whilst|while|however|but|by contrast)\b|但是|然而|而且)",
    re.I,
)
_SKIP = re.compile(
    r"^(?:contents\b|table of contents\b|目录|参考文献|参考书目|references\b|"
    r"bibliography\b|[>]|endnotes?\b|exercise\s+\d+|chapter overview\b|摘要目录)",
    re.I,
)
_NEGATION = re.compile(
    r"\b(?:not|never|cannot|fails? to|failed to|no (?:effect|relation(?:ship)?|"
    r"evidence|significant)|insignificant|breaks? down|ceases? to)\b|"
    r"不能|并不|并非|没有|不足以|不显著|失效|未能|无法|无效|无显著",
    re.I,
)
_PASSIVE = re.compile(r"\b(?:by|using|with|based on)\b|通过|依据|基于|根据|采用|利用|使用|用", re.I)
_APPLY = re.compile(r"\b(?:us\w*|appl\w*|based on|with)\s*$|(?:用|采用|利用|以|基于)\s*$", re.I)
_INTRO = re.compile(
    r"\b(?:use|using|apply|applying|employ|employing)\s+(?:the\s+)?|(?:用|采用|利用|借助)", re.I
)
_GOAL = re.compile(r"\b(?:to|in order to|for)\b|(?:来|以便|用于|用以|从而|可)", re.I)
_STOPS = re.compile(
    r"\b(?:weekly|monthly|quarterly|annually|yearly)\b|周频|月频|月度|每周|每月", re.I
)
_SIDE_CLAUSE = re.compile(
    r"[,，:：。！？!?\u2022]|"
    r"\b(?:when|which|whose|although|since|such as|e\.g\.|including|i\.e\.)\b|"
    r"之所以|研究了|指出|发现|表明|如果|那么|之中|包括|例如|如下|与此同时",
    re.I,
)
_EN_SUBJECT_GAP = re.compile(
    r"\s*(?:(?:can|could|may|might|should|must|will|would|helps? (?:to )?|has been|have been|"
    r"is|are|was|were|be|been|being|do|does|did|never|not|often|always|also|typically|"
    r"tends? to|more|less|strongly|weakly|significantly|directly|in practice|"
    r"theory suggests|is used to|are used to|can be used to|could be used to|"
    r"approach|measure|effect|strategy|indicator|method|model|signal|rule|series|"
    r"stocks?|strategies|systems?|indicators|filters?|estimates?|tests?|results?|"
    r"ratio|statistic|features?|values?|line|data|information|is designed to|is intended to|"
    r"may be used to|can help to|can help|helps?|made it possible to|"
    r"surges?|returns?|widely|generally|accurately|conceivably|alleged to|supposed to|"
    r"in order to)\b\s*)*",
    re.I,
)
_ZH_SUBJECT_GAP = re.compile(
    r"\s*(?:(?:了|将|会|能|可|不|未|越|都|就|较|更|能够|可以|能够用来|可以用来|"
    r"用于|用以|用来|旨在|有助于|从而|来|以便|显著|有效|明显|直接|经常|通常|"
    r"往往|可能|或许|确实|并不能|并未|并不|并没有|必须|一定|几乎|主要|显然|"
    r"指标|因子|因数|方法|模型|策略|效应|现象|信号|水平|缺失|不足|"
    r"的(?:指标|方法|策略|信号|模型|程度|作用|效果|大小|变化)?)\s*)*"
)
_COORDINATE = re.compile(r"\s*(?:and|with|与|和|同|跟)\s*", re.I)
_TAIL_PREDICATE = re.compile(r"\s*(?:呈|呈现|存在|有|是|为|显著|成|没有|并无|并不)*\s*")
_LINK = re.compile(r"\s*(?:and|or|versus|vs\.?|以及|或者|、|和|与)\s*", re.I)
_POSNEG = {"positive", "negative", "correlates", "absent"}
_CONSTRUCTION_OUTCOMES = {"position", "signal", "strategy", "exposure", "industry"}
_FAILURE_PREDICATES = {"absent", "forecast_failed", "omit"}
_PEER_TERMS = {"high_risk_peer", "high_vol_peer", "low_vol", "low_risk"}
_PASSIVE_AFTER = re.compile(r"\s*(?:by\b|于|受)", re.I)
_METHODOLOGY = {"reversion", "pairs", "autocorrelation", "cov", "risk_parity", *_METHOD}
_METHOD_COMPLEMENT = re.compile(
    r"\s+(?:the |a |an )?(?:(?:published|specified|proposed|existing|historical) )?"
    r"(?:strategy|series|data|returns|model|signals?|method|distribution|procedure)\s+",
    re.I,
)
_TARGET_MODIFIER = re.compile(
    r"\b(?:relative to|versus|vs\.?|compared (?:to|with))\b|相比|相对于", re.I
)
_TARGET_CLAUSE = re.compile(
    r"\b(?:as|if|unless)\b|(?:将|可能|就|则)?(?:会|能|可以)(?=提高|降低|影响|预测|反映)|"
    r"(?<=时)(?:将|就|则|会)",
    re.I,
)
_COMPARISON_TABLE = re.compile(
    r"\b(?:price|volume|breadth|indicator)\s{2,}(?:interpretation|signal|reading)\b|"
    r"\b(?:rising|falling|unchanged)\s+(?:breadth|volume|price)\b.*"
    r"\b(?:rising|falling|unchanged)\s+(?:breadth|volume|price)\b",
    re.I,
)


def _short_gap(text: str) -> bool:
    return len(text) <= 46 and not _SIDE_CLAUSE.search(text)


def _subject_gap(text: str) -> bool:
    kept = _REGIMES.sub("", text.strip())
    return bool(_EN_SUBJECT_GAP.fullmatch(kept) or _ZH_SUBJECT_GAP.fullmatch(kept))


@dataclass(frozen=True)
class Match:
    key: str
    start: int
    end: int


@dataclass(frozen=True)
class Argument:
    subject: Match
    predicate: Match
    outcome: Match
    conditions: tuple[Match, ...]
    supporting: tuple[Match, ...]
    text: str
    start: int
    paragraph: Normalized
    cross_sentence: bool
    orientation: int
    denied: bool

    @property
    def use(self) -> Use:
        use = _PREDICATES[self.predicate.key].use
        if self.denied:
            return "validation"
        if self.subject.key in _METHOD and use in {"signal", "measurement"}:
            return "validation"
        if self.predicate.key == "reduces" and self.outcome.key in {
            "return",
            "relative_return",
            "net_return",
            "direction",
            "price_level",
        }:
            return "measurement"
        return use

    def score(self) -> tuple[int, int, int, int]:
        size = self.subject.end - self.subject.start + self.outcome.end - self.outcome.start
        span = max(self.subject.end, self.outcome.end) - min(self.subject.start, self.outcome.start)
        signal = _PREDICATES[self.predicate.key].strength
        return self.orientation + signal + bool(self.conditions), -span, size, -self.start


def _named(pattern: re.Pattern[str], text: str, offset: int = 0) -> Iterator[Match]:
    for m in pattern.finditer(text):
        assert m.lastgroup is not None
        yield Match(m.lastgroup, m.start() + offset, m.end() + offset)


def _terms(text: str, offset: int) -> tuple[list[Match], list[Match]]:
    matches = sorted(
        (
            Match(key, m.start() + offset, m.end() + offset)
            for key, pattern in _TERM_PATTERNS.items()
            for m in pattern.finditer(text)
        ),
        key=lambda m: (m.start, -(m.end - m.start), m.key not in _CONCEPTS),
    )
    concepts: list[Match] = []
    outcomes: list[Match] = []
    for match in matches:
        if any(a.start <= match.start and a.end >= match.end for a in outcomes):
            continue
        if match.key in _CONCEPTS:
            if concepts and match.start < concepts[-1].end:
                continue
            concepts.append(match)
        outcomes.append(match)
    return concepts, outcomes


def _noise(text: str) -> bool:
    return bool(
        _CAPTION.match(text)
        or _SKIP.match(text)
        or _COMPARISON_TABLE.search(text)
        or text.rstrip().endswith(("?", "？"))
        or len(re.findall(r"[a-zA-Z]{2,}|" + _HAN, text)) < 4
    )


def _orientation(text: str, start: int, s: Match, v: Match, o: Match) -> int:
    def gap(first: Match, last: Match) -> str:
        return text[first.end - start : last.start - start]

    if v.key in {"sort", "construct"} and o.key not in _CONSTRUCTION_OUTCOMES:
        return 0
    if v.key == "outperform" and o.key not in _PEER_TERMS:
        return 0
    if s.end <= v.start and v.end <= o.start:
        before, after = gap(s, v), gap(v, o)
        # Relative clauses attach only to the immediately preceding typed noun.
        before = re.sub(r"^\s*,\s*which\s+|^\s*，其", "", before, flags=re.I)
        if (
            not _short_gap(before)
            or not _short_gap(after)
            or _TARGET_MODIFIER.search(after)
            or _TARGET_CLAUSE.search(after)
        ):
            return 0
        if _PASSIVE_AFTER.match(after) and v.key != "sort":
            return 0
        if v.key == "improves" and re.match(r"\s+with\b|\s*随", after, re.I):
            return 0
        introduced = _INTRO.search(text[max(0, s.start - start - 19) : s.start - start])
        if _subject_gap(before) or (introduced and _GOAL.search(before)):
            return 6
        if v.key == "estimate" and re.fullmatch(
            r"\s+(?:is|are) (?:(?:widely |generally )?considered (?:to be )?)?"
            r"(?:one of the best|the best way to accurately|truly the best way to accurately|"
            r"the best|a good|a useful)\s*",
            before,
            re.I,
        ):
            return 6
        # Post-modifiers can describe a measure without introducing a new subject.
        if re.fullmatch(r"\s+of (?:\w+[- ]?){1,4}\s*", before, re.I):
            return 3
        if v.key == "diagnostic_design" and _METHOD_COMPLEMENT.fullmatch(before):
            return 6
    if o.end <= v.start and v.end <= s.start:
        # Passive measurement/forecast or a directional link explicitly attributed to X.
        passive = v.key in {
            "predict",
            "estimate",
            "explains",
            "test",
            "raises",
            "reduces",
            "construct",
        }
        if (
            passive
            and _subject_gap(gap(o, v))
            and _short_gap(gap(v, s))
            and _PASSIVE.search(gap(v, s))
        ):
            return 6
    if v.key in _POSNEG and v.start >= max(o.end, s.end):
        first, second = sorted((s, o), key=lambda m: m.start)
        if _COORDINATE.fullmatch(gap(first, second)) and _TAIL_PREDICATE.fullmatch(gap(second, v)):
            return 6
    if v.key in {"sort", "construct", "optimize", "control", "test", "estimate"}:
        # Verb-led methods: 'estimate the risk using covariance'.
        if v.end <= o.start and o.end <= s.start:
            via = gap(o, s)
            tool = _APPLY.search(via) or (v.key == "estimate" and re.fullmatch(r"\s+by\s+", via))
            if _short_gap(gap(v, o)) and _short_gap(via) and tool:
                return 6
            if (
                v.key == "estimate"
                and _short_gap(gap(v, o))
                and re.fullmatch(r"\s*(?:known as|called|is termed|即|称为)\s*", gap(o, s), re.I)
            ):
                return 6
        if v.key == "sort" and v.end <= s.start and s.end <= o.start:
            if _short_gap(gap(v, s)) and re.search(r"\bto (?:build|form|construct)\b", gap(s, o)):
                return 6
    if v.key == "diagnostic_design" and v.end <= s.start and s.end <= o.start:
        if re.fullmatch(r"\s*(?:(?:the|a)\s+)?", gap(v, s), re.I) and re.fullmatch(
            r"\s+(?:analysis |test(?:ing)? )?(?:is|are) to (?:determine|assess|evaluate|test)\s+"
            r"(?:(?:the|a)\s+)?",
            gap(s, o),
            re.I,
        ):
            return 6
    return 0


def _arguments(
    text: str, start: int, paragraph: Normalized, previous: Statement | None
) -> Iterator[Argument]:
    if _noise(text) or len(text) > 520:
        return
    verbs = tuple(_named(_VERBS, text, start))
    if not verbs:
        return
    subjects, outcomes = _terms(text, start)
    context = text
    cross = False
    carry = _CARRY.match(text)
    if previous and carry and previous.end - previous.start <= 230:
        prior, _ = _terms(previous.text, previous.start)
        if len({m.key for m in prior}) == 1 and not subjects:
            subjects = prior[-1:]
            cross = True
            context = previous.text + " " + text
    market = bool(_MARKET_CONTEXT.search(context))
    conditions = tuple(_named(_REGIMES, text, start))
    for s in subjects:
        if not market and not (s.key in _METHOD and _METHOD_CONTEXT.search(context)):
            # A closed set of inherently financial indicators can carry the domain.
            if s.key not in {
                "xs_momentum",
                "ts_momentum",
                "breadth",
                "new_extrema",
                "directional_volume",
                "breadth_divergence",
                "low_vol",
                "low_risk",
                "range",
                "skew",
                "tail",
                "kurtosis",
                "calendar",
                "size",
                "amihud",
                "spread",
                "vwap",
                "limits",
                "halt",
                "reward_risk",
                "risk_parity",
                "disposition",
                "loss_aversion",
                "order_flow",
                "idio",
                "beta",
                *_METHODOLOGY,
            } and not any(
                o.key in {"return", "relative_return", "direction", "turns", "signal"}
                for o in outcomes
            ):
                continue
        for v in verbs:
            for o in outcomes:
                if s.key == o.key or not (o.end <= s.start or s.end <= o.start):
                    continue
                if not (o.end <= v.start or o.start >= v.end):
                    continue
                if max(s.end, v.end, o.end) - min(s.start, v.start, o.start) > (
                    260 if cross else 120
                ):
                    continue
                orientation = (
                    2
                    if cross
                    and carry
                    and v.end <= o.start
                    and _subject_gap(text[carry.end() : v.start - start])
                    and _short_gap(text[v.end - start : o.start - start])
                    else _orientation(text, start, s, v, o)
                    if not cross
                    else 0
                )
                if not orientation:
                    continue
                # Do not skip over the actual argument of a different intervening verb.
                if any(v.end <= other.start < o.start for other in verbs):
                    continue
                negation = _NEGATION.search(
                    text[max(0, s.end - start, v.start - start - 20) : v.start - start]
                )
                denied = bool(negation)
                extra = tuple(
                    term
                    for term in outcomes
                    if term != s
                    and term != o
                    and term.start > o.end
                    and term.start - o.end <= 18
                    and _LINK.fullmatch(text[o.end - start : term.start - start])
                )
                yield Argument(
                    s,
                    v,
                    o,
                    conditions,
                    extra,
                    context,
                    start,
                    paragraph,
                    cross,
                    orientation,
                    denied,
                )


def _term(match: Match) -> lex.Term:
    return _CONCEPTS[match.key][1] if match.key in _CONCEPTS else lex.OUTCOMES[match.key]


def _explicit_missing(text: str, use: Use) -> set[str]:
    missing = {m.key for m in _named(_REQUIRES, text)}
    if _NON_EQUITY.search(text):
        missing.add("source_non_equity_observations")
    if _LOOKAHEAD_INPUT.search(text) or (use != "validation" and _FUTURE_INPUT.search(text)):
        missing.add("future_realizations")
    if _STOPS.search(text) and use == "signal":
        missing.add("source_horizon_observations")
    return missing


def guard_legacy_inputs(
    tags: Annotation, raw: str, source: dict[str, Any], audit: dict[str, Any]
) -> Annotation:
    """Retain the v2 argument but apply v3's input exclusions to its evidence sentence."""
    if tags.transferability == Transferability.NON_TRANSFERABLE:
        return tags
    evidence = audit["evidence"]
    spans = [evidence[key]["span"] for key in ("primary_concept", "outcome", "relation")]
    lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)
    context = " ".join(
        statement.text
        for statement, paragraph in _statements(_normalize(raw), source)
        if (span := paragraph.span(statement.start, statement.end))[0] < hi and span[1] > lo
    )
    new = _explicit_missing(context, audit["use_kind"]) - set(tags.unimplementable_fields)
    if not new:
        return tags
    tags = tags.model_copy(
        update={
            "transferability": Transferability.NON_TRANSFERABLE,
            "required_fields": sorted(new | set(tags.required_fields)),
            "unimplementable_fields": sorted(new | set(tags.unimplementable_fields)),
            "proxy_hints": [],
        }
    )
    audit["proxies"] = []
    return validate_annotation(tags, source_text=raw, strict=True)


def _render(argument: Argument, raw: str) -> tuple[Annotation, tuple[str, ...]]:
    s, v, o = argument.subject, argument.predicate, argument.outcome
    subject, outcome = _term(s), _term(o)
    related = tuple(_term(a) for a in argument.supporting)
    chinese = len(re.findall(_HAN, argument.text)) >= 5
    use = argument.use
    fields = set(subject.fields + outcome.fields).union(*(term.fields for term in related))
    fields.update(_explicit_missing(argument.text, use))
    missing = fields.difference(AVAILABLE_FIELDS)
    proxy_ids = {term.proxy for term in (subject, outcome, *related) if term.proxy}
    proxies = [
        lex.PROXIES[key]
        for key in sorted(proxy_ids)
        if use in lex.PROXIES[key].uses and missing & lex.PROXIES[key].source_fields
    ]
    supplemented = set().union(*(proxy.source_fields for proxy in proxies))
    tier = (
        Transferability.DIRECT
        if not missing
        else Transferability.PROXYABLE
        if missing <= supplemented
        else Transferability.NON_TRANSFERABLE
    )
    pred = (
        _PREDICATES["absent"]
        if argument.denied and v.key not in _FAILURE_PREDICATES
        else _PREDICATES[v.key]
    )
    label = (lambda term: term.zh) if chinese else (lambda term: term.en)
    target = label(outcome)
    summary = (pred.zh if chinese else pred.en).format(s=label(subject), o=target)
    if not chinese:
        summary = summary[:1].upper() + summary[1:]
    hints = (
        [
            ("构建者推断：" + proxy.zh if chinese else "Builder inference: " + proxy.en)
            for proxy in proxies
        ]
        if tier == Transferability.PROXYABLE
        else []
    )
    formula_lines = [line for line in raw.splitlines() if _FORMULA.search(line)]
    return Annotation(
        factor_family=_CONCEPTS[s.key][0],
        transferability=tier,
        required_fields=sorted(fields),
        unimplementable_fields=sorted(missing),
        proxy_hints=hints,
        decay_symptoms=[],
        has_formula=bool(formula_lines),
        is_formula_list=sum(map(len, formula_lines)) * 2 > len(raw),
        mechanism_summary=summary,
        applicable_regimes=list(
            dict.fromkeys(_CONDITIONS[m.key][2 if chinese else 1] for m in argument.conditions)
        ),
        failure_modes=[
            "不宜把这一关系视作已验证的信号。"
            if chinese
            else "Do not treat the unsupported link as a validated signal."
        ]
        if argument.denied or v.key in _FAILURE_PREDICATES
        else [],
    ), tuple(proxy.name for proxy in proxies) if hints else ()


def extract_local_v3(
    raw: str, source: dict[str, Any], audit: dict[str, Any] | None = None
) -> Annotation | None:
    candidates: list[Argument] = []
    previous = None
    for sentence, paragraph in _statements(_normalize(raw), source):
        if previous and previous.paragraph != sentence.paragraph:
            previous = None
        if _noise(sentence.text):
            previous = None
            continue
        start = 0
        for boundary in [
            *(m.start() for m in _SEGMENTS.finditer(sentence.text)),
            len(sentence.text),
        ]:
            candidates.extend(
                _arguments(
                    sentence.text[start:boundary],
                    sentence.start + start,
                    paragraph,
                    previous if not start else None,
                )
            )
            # Advance across the separator, not into its adjoining clause.
            if match := _SEGMENTS.match(sentence.text, boundary):
                start = match.end()
        previous = sentence
    for argument in sorted(candidates, key=Argument.score, reverse=True):
        tags, proxies = _render(argument, raw)
        try:
            validate_annotation(tags, source_text=raw, strict=True)
        except UnsafeAnnotation:
            continue
        if audit is not None:

            def span(m: Match, paragraph: Normalized = argument.paragraph) -> dict[str, Any]:
                return {"id": m.key, "span": list(paragraph.span(m.start, m.end))}

            audit.pop("reject_reason", None)
            audit.update(
                extractor="v3_composed",
                use_kind=argument.use,
                cross_sentence=argument.cross_sentence,
                evidence={
                    "primary_concept": span(argument.subject),
                    "relation": span(argument.predicate),
                    "outcome": span(argument.outcome),
                    "conditions": [span(m) for m in argument.conditions],
                    "supporting": [span(m) for m in argument.supporting],
                },
                proxies=[
                    {"id": proxy.name, "available_fields": list(proxy.daily_fields)}
                    for proxy in lex.PROXIES.values()
                    if proxy.name in proxies
                ],
            )
        return tags
    return None
