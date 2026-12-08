"""Bind locally observed arguments to controlled, provenance-bearing mechanism cards."""

from __future__ import annotations

import hashlib
import re
import unicodedata as ud
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bookalpha.schemas.common import AVAILABLE_FIELDS, Transferability

from . import local_tag_frames, local_tag_lexicon, providers
from .local_tag_frames import FRAMES
from .local_tag_lexicon import CONCEPTS, EDGES, Use
from .providers import _FORMULA, Annotation, UnsafeAnnotation, validate_annotation

VERSION_V2 = "local_rules_v2.1"
RULESET_SHA256 = hashlib.sha256(
    Path(__file__).read_bytes()
    + Path(local_tag_frames.__file__).read_bytes()
    + Path(local_tag_lexicon.__file__).read_bytes()
    + Path(providers.__file__).read_bytes()
).hexdigest()

_HAN = r"[\u3400-\u9fff]"
_BIB_HEADING = re.compile(
    r"(?:参考文献|参考书目|references|bibliography|works cited)\s*[:：]?", re.I
)
_BIB_ENTRY = re.compile(
    r"^(?:\[\d+\]\s*)?(?:(?:[A-Z][a-z’'-]+,\s*(?:[A-Z]\.?|[A-Z][a-z]+ )|"
    r"[\u3400-\u9fff]{2,5}[、，,]).{0,100}\b(?:18|19|20)\d{2}[a-z]?\b|"
    r"\[\d+\].{0,90}(?:19|20)\d{2})"
)
_BIB_TAIL = re.compile(
    r"doi\.org/|ssrn\.com/|^\s*(?:https?://|available at:)|"
    r"\b(?:journal of|working paper|university press)\b.{0,70}\b\d+[ ,:(]+[\d–-]+",
    re.I,
)
_CAPTION = re.compile(
    r"^(?:(?:figure|fig\.?|table|exhibit|chart)\s*\d+(?:[.-]\d+)*\s*[:. -]*|"
    r"(?:图|表)\s*\d+(?:[.\-–]\d+)*\s*[:. -]*)"
    r"(?![a-z])",
    re.I,
)
_CAPTION_PROSE = re.compile(
    r"^(?:shows?\b|illustrates?\b|suggests?\b|reports?\b|显示|表明|展示|说明)", re.I
)
_ADMIN = re.compile(
    r"^(?:copyright\b|all rights reserved|isbn\b|printed in\b|图书在版编目|"
    r"版权所有|保留所有权利|本书由.{0,20}出版|致谢\s*$|acknowledg\w+\s*$)",
    re.I,
)
_CONTENTS = re.compile(r"(?:[.·…]\s*){3,}\d+\s*$")
_CODE = re.compile(
    r"^(?:[>$]{1,3} |(?:import|def|class|print|return|pip install)\s+[\w.(]|"
    r"from \S+ import |if .*:\s*$|for .*:\s*$|(?:In|Out)\s*\[\d*\]:|#(?:include|define)\b|"
    r"[\w.]+\s*\([^)]*\)\s*;?$|[\w.]+\s*=\s*.+)",
)
_CELL = re.compile(r"\S\s{3,}\S|\S\t+\S")
_ROW_LABEL = re.compile(
    r"^(?:mean|std|median|min|max|收益率|均值|标准差|分位数|组合\s*\d+)\s+\S*[\d+−-]", re.I
)
_INLINE_MATH = re.compile(
    r"\$[^$\n]+\$|\\\(.+?\\\)|\\frac\{[^}]*\}\{[^}]*\}|"
    r"(?<!\w)[a-zα-ωΑ-Ω][\w()[\]′]*(?:\s*[=∝≈≥≤]\s*)[^,，。;；\n]+",
    re.I,
)
_CHAPTER = re.compile(r"^(?:第[一二三四五六七八九十\d]+章\s*|chapter\s+\d+[\s.:]|#{1,6}\s+)", re.I)
_SENTENCE = re.compile(r"[。！？!?]+|(?<!\b[A-Z])\.(?=\s+[A-Z]|$)")
_CLAUSE = re.compile(r"[;；]\s*|\s+(?=(?:whereas|while|but|however|by contrast)\s)", re.I)
_CARRY = re.compile(
    r"^(?:这种(?:指标|度量|方法|现象|效应|关系|安排)|该(?:指标|方法|现象|效应|关系)|"
    r"它|这|反之|然而|相反|因此|由此|值得一提的是[，,]该文|"
    r"(?:this|that) (?:measure|method|effect|relation|result|indicator)\b|"
    r"(?:it|therefore|however|conversely|by contrast)\b)",
    re.I,
)
_UNFINISHED = re.compile(
    r"^(?:本[书章节].{0,20}(?:将|介绍)|下一[章节]|in this chapter|the next chapter|"
    r"we (?:will|shall) (?:review|discuss))",
    re.I,
)
_NON_EQUITY = re.compile(
    r"\b(?:commodit(?:y|ies)|currenc(?:y|ies)|(?:treasury|corporate) bonds?)\b|商品期货|外汇|国债",
    re.I,
)


@dataclass(frozen=True)
class Normalized:
    text: str
    offsets: tuple[tuple[int, int], ...]

    def span(self, start: int, end: int) -> tuple[int, int]:
        return self.offsets[start][0], self.offsets[end - 1][1]


def _normalize(raw: str) -> Normalized:
    # NFKC can expand ligatures or contract a base plus combining marks. Preserve both.
    chars: list[str] = []
    offsets: list[tuple[int, int]] = []
    i = 0
    while i < len(raw):
        end = i + 1
        while end < len(raw) and ud.combining(raw[end]):
            end += 1
        item = ud.normalize("NFKC", raw[i:end])
        if item == "\r":
            if raw[end : end + 1] == "\n":
                end += 1
            item = "\n"
        if item == "\u00ad" and re.match(r"[ \t]*\r?\n", raw[end:]):
            item = "-"  # Preserve the wrap marker until prose lines are joined.
        if item not in {"\u00ad", "\u200b", "\ufeff"}:
            chars.extend(item)
            offsets.extend([(i, end)] * len(item))
        i = end
    return Normalized("".join(chars), tuple(offsets))


@dataclass(frozen=True)
class Statement:
    text: str
    start: int
    end: int
    paragraph: int


def _paragraphs(normalized: Normalized, source: dict[str, Any]) -> Iterator[Normalized]:
    """Return only prose runs; every excluded line breaks sentence continuity."""
    text = normalized.text
    buffer: list[str] = []
    offsets: list[tuple[int, int]] = []
    fence: str | None = None
    table = False
    math_end: str | None = None
    bibliography = False

    def flush() -> Normalized:
        part = Normalized("".join(buffer), tuple(offsets))
        buffer.clear()
        offsets.clear()
        return part

    if source.get("page") is not None and _BIB_HEADING.fullmatch(str(source.get("chapter", ""))):
        # PDF bookmarks apply to physical pages. Still require local bibliography evidence.
        if _BIB_TAIL.search(text) or sum(bool(_BIB_ENTRY.match(s)) for s in text.splitlines()) >= 2:
            return
    for line_match in re.finditer(r"[^\n]*(?:\n|$)", text):
        value = line_match[0].strip()
        start = line_match.start() + len(line_match[0]) - len(line_match[0].lstrip())
        marker = re.match(r"(\x60{3,}|~{3,})", value)
        if marker:
            delim = marker[0][0]
            if fence is None:
                fence = delim
            elif fence == delim and marker[0] == value:
                fence = None
        table = table or bool(re.search(r"<table\b", value, re.I))
        bibliography = bibliography or bool(_BIB_HEADING.fullmatch(value))
        if _CHAPTER.match(value) and not _BIB_HEADING.fullmatch(value):
            bibliography = False
        math = bool(math_end)
        if math_end and math_end in value:
            math_end = None
        elif not math_end:
            for begin, end in (("$$", "$$"), (r"\[", r"\]"), (r"\begin{", r"\end{")):
                if value.startswith(begin):
                    math = True
                    if end not in value[len(begin) :]:
                        math_end = end
                    break
        caption = _CAPTION.match(value)
        caption_only = bool(caption and not _CAPTION_PROSE.match(value[caption.end() :]))
        bib_entry = bool(_BIB_ENTRY.match(value) or _BIB_TAIL.search(value))
        long_prose = len(value) >= 100 and bool(re.search(r"。|[.!?]$", value))
        if bibliography and long_prose and not bib_entry and not _CONTENTS.search(value):
            # An EPUB heading can label a giant section; later prose remains eligible.
            bibliography = False
        pure_formula = bool(
            _FORMULA.search(value)
            and len(re.findall(_HAN + r"|[a-zA-Z]{3,}", _INLINE_MATH.sub(" ", value))) < 5
        )
        skip = (
            not value
            or marker
            or fence
            or table
            or math
            or bibliography
            or bib_entry
            or caption_only
            or _CONTENTS.search(value)
            or _ADMIN.match(value)
            or _CHAPTER.match(value)
            or _CODE.match(value)
            or pure_formula
            or value.count("|") >= 2
            or _ROW_LABEL.match(value)
            or _CELL.search(value)
            or re.fullmatch(r"[\d.,() −–+-]+", value)
        )
        if table and re.search(r"</table\s*>", value, re.I):
            table = False
        if skip:
            if buffer:
                yield flush()
            continue
        # Blank math spans without shifting their original positions.
        value = _INLINE_MATH.sub(lambda m: " " * len(m[0]), value)
        if buffer:
            if re.search(r"[a-z][-‐‑]$", buffer[-1]) and re.match("[a-z]", value):
                buffer[-1] = buffer[-1][:-1]
                offsets.pop()
            elif not (re.search(_HAN + "$", buffer[-1]) and re.match(_HAN, value)):
                buffer.append(" ")
                offsets.append((offsets[-1][1], normalized.offsets[start][0]))
        buffer.append(value)
        offsets.extend(normalized.offsets[start : start + len(value)])
    if buffer:
        yield flush()


def _statements(
    normalized: Normalized, source: dict[str, Any]
) -> Iterator[tuple[Statement, Normalized]]:
    for number, paragraph in enumerate(_paragraphs(normalized, source)):
        start = 0
        for stop in [*(m.end() for m in _SENTENCE.finditer(paragraph.text)), len(paragraph.text)]:
            value = paragraph.text[start:stop]
            lo = start + len(value) - len(value.lstrip())
            hi = start + len(value.rstrip())
            if hi > lo:
                yield Statement(paragraph.text[lo:hi], lo, hi, number), paragraph
            start = stop


Span = tuple[int, int]


@dataclass(frozen=True)
class Atom:
    key: str
    span: Span


@dataclass(frozen=True)
class Argument:
    subject: Atom
    object: Atom
    verb: Atom
    use: Use
    conditions: tuple[Atom, ...]
    sentence: Statement
    paragraph: Normalized
    priority: int = 0
    cross_sentence: bool = False
    supporting: tuple[Atom, ...] = ()


# Each predicate has a closed rendering. Both direction and epistemic strength matter.
_VERBS = {
    "absent": r"不再显著|并不显著|不显著|没有显著|没有明显|没有证据|不存在|"
    r"not (?:statistically )?significant|no "
    r"(?:significant|clear) (?:\w+\s+){0,2}(?:relation|effect)|"
    r"no longer (?:predicts?|works?)",
    "fail": r"无法|不能|不足以|不再适[合用]|并不意味着|"
    r"\b(?:fail(?:s|ed)? to|cannot|does not (?:capture|explain|predict)|"
    r"doesn't (?:capture|explain)|not sufficient)\b",
    "down": r"负相关|负向影响|反向关系|成反比|降低|减少|压低|弱于|低于|恶化|"
    r"negative (?:association|relation|correlation)|"
    r"negatively (?:related|associated|correlated)|inverse(?:ly)? (?:related|associated)|"
    r"\b(?:reduce[sd]?|reducing|decreases?|lowers?|erodes?|weaker than|lower than)\b",
    "up": r"正相关|正向影响|同向关系|成正比|提高|增加|扩大|加剧|强于|高于|跑赢|"
    r"positively (?:related|associated|correlated)|"
    r"\b(?:increases?|raises?|amplifies|higher than|outperforms?)\b",
    "reverse": r"反转|回补|反向调整|价格反弹|\b(?:reverts?|reverses?|rebounds?)\b",
    "persist": r"延续|持续性?|继续上涨|继续跑赢|强者恒强|\b(?:persists?|continue(?:s)? to)\b",
    "predict": r"预测|预示|可用于预判|\b(?:predicts?|forecasts?|anticipates?)\b",
    "confirm": r"验证|确认|\b(?:confirms?|corroborates?)\b",
    "diverge": r"背离|\bdiverges? from\b",
    "explain": r"归因于|源于|解释|\b(?:explains?|accounts? for|attribut\w* to)\b",
    "lead": r"导致|引起|使得|造成|领先|\b(?:leads? to|results? in|causes?|precedes?)\b",
    "delay": r"延缓|推迟|延迟|阻碍|\b(?:delays?|impedes?|slows?)\b",
    "measure": r"衡量|度量|测量|估计|估算|刻画|用作|计算|求出|得到|以.{0,18}为指标|"
    r"\b(?:measur\w*|estimat\w*|quantif\w*|comput\w*)\b",
    "reflect": r"反映|表征|体现|代表|\b(?:reflects?|represents?|captures?)\b",
    "depend": r"依赖于|取决于|\bdepends? on\b",
    "set": r"决定|确定|分配|构建|配置|生成|设置|"
    r"\b(?:determines?|sets?|constructs?|allocat\w*|forms?)\b",
    "equal": r"等价|等同|相等|均等|相同|\b(?:equivalent|equalizes?|equal to|identical to)\b",
    "sensitive": r"敏感|轻微.{0,15}巨大|细微.{0,20}波动|\b(?:sensitive|sensitivity|unstable)\b",
    "preserve": r"保留|保持|维持|\b(?:preserv\w*|maintain\w*|retain\w*)\b",
    "hide": r"不公开|无法观察|不可见|隐藏|不披露|\b(?:conceals?|hides?|undisclosed|unobservable)\b",
}
_VERB_RE = re.compile("|".join(rf"(?P<{key}>{value})" for key, value in _VERBS.items()), re.I)
_NEGATE = re.compile(
    r"(?:未能|并未|并不|不能|不会|不一定|无法|难以|不可以|"
    r"\b(?:not|never|fails? to|cannot|could not|no evidence)\b).{0,14}$",
    re.I,
)
_COMPARE = re.compile(r"相关|成[反正]比|related|associated|correlation", re.I)
_PAIR = re.compile(r"和|与|同|及|跟|\band\b|\bwith\b|\bbetween\b", re.I)
_MEASURE_REVERSE = re.compile(
    r"受到|根据|取决于|依赖于|归因于|源于|由|(?:using|based on|depends? on|attribut\w* to|"
    r"determined by|is (?:measured|estimated|computed|explained) (?:by|using))",
    re.I,
)
_ASSUMPTION = re.compile(
    r"仅当|只有|当.{0,32}(?:时|则)|在.{0,24}(?:中|下|后)|"
    r"if\b|when\b|conditional on|only when|after controlling for|given\b",
    re.I,
)
_CONDITIONS: dict[str, tuple[re.Pattern[str], str, str]] = {
    "monthly": (
        re.compile(r"每月|月度|月频|月末|月均|月平均|\bmonth(?:ly|[- ]end)\b", re.I),
        "monthly measurement or portfolio formation",
        "原研究采用月度观察或组建口径",
    ),
    "daily": (re.compile(r"日频|日度|每日|\bdaily\b", re.I), "daily observations", "逐日观测"),
    "long_horizon": (
        re.compile(r"长期(?:内|而言|来看)|长时期|over (?:the )?long|long[- ]term", re.I),
        "a longer evaluation horizon",
        "按更长的区间评估",
    ),
    "short_horizon": (
        re.compile(r"短期(?:内)?|短时间|short[- ]term|short horizon", re.I),
        "the stated short horizon",
        "来源所述的短时期",
    ),
    "bear": (
        re.compile(r"熊市|市场下行|bear market|market downturn", re.I),
        "falling markets",
        "市场处于下行阶段",
    ),
    "bull": (
        re.compile(r"牛市|市场上行|bull market|rising market", re.I),
        "rising markets",
        "市场处于上行阶段",
    ),
    "equal_corr": (
        re.compile(
            r"(?:两两)?相关(?:系数|性).{0,5}(?:相等|相同|一致)|"
            r"(?:equal|identical|constant) (?:pairwise )?correlations",
            re.I,
        ),
        "equal correlations across pairs",
        "各资产对具有相同的相关程度",
    ),
    "earnings_control": (
        re.compile(r"控制.{0,10}(?:盈利|盈余)|controll\w* for (?:profitability|earnings)", re.I),
        "controlling for reported corporate results",
        "控制披露的经营表现后",
    ),
    "gains": (
        re.compile(r"浮盈|账面盈利|账面获利|unrealized gains?|sitting on gains", re.I),
        "investors with gains on their holdings",
        "投资者持仓尚有账面获利",
    ),
    "losses": (
        re.compile(r"浮亏|账面亏损|unrealized losses?|sitting on losses", re.I),
        "investors with losses on their holdings",
        "投资者持仓尚有账面亏损",
    ),
    "informed_high": (
        re.compile(r"知情交易概率较[高大]|high probability of informed trading", re.I),
        "greater incidence of informed trading",
        "知情交易较为可能",
    ),
    "informed_low": (
        re.compile(r"知情交易概率较[低小]|low probability of informed trading", re.I),
        "lower incidence of informed trading",
        "知情交易较少出现",
    ),
}


def _entities(sentence: str) -> dict[str, list[Atom]]:
    found = {}
    for key, concept in CONCEPTS.items():
        if atoms := [Atom(key, m.span()) for m in concept.pattern.finditer(sentence)]:
            found[key] = atoms
    return found


def _conditions(text: str, start: int) -> tuple[Atom, ...]:
    atoms = []
    qualifies = bool(_ASSUMPTION.search(text))
    for key, (pattern, _, _) in _CONDITIONS.items():
        if not qualifies and key not in {"monthly", "daily", "short_horizon", "long_horizon"}:
            continue
        if hit := pattern.search(text):
            atoms.append(Atom(key, (start + hit.start(), start + hit.end())))
    return tuple(atoms)


def _nonoverlap(a: Span, b: Span) -> bool:
    return a[1] <= b[0] or b[1] <= a[0]


def _connected(text: str, sub: Span, obj: Span, verb: Span, kind: str, *, cross: bool) -> bool:
    # Only tightly bound roles are permitted. List separators and contrasts break binding.
    if cross:
        return 0 <= obj[0] - verb[1] <= 38
    if not _nonoverlap(sub, obj):
        return False
    a, b = sorted((sub, obj))
    literal = text[verb[0] : verb[1]]
    if sub[1] <= verb[0] and verb[1] <= obj[0]:
        left, right = text[sub[1] : verb[0]], text[verb[1] : obj[0]]
        return (
            len(left) <= 32
            and len(right) <= 38
            and not re.search(r"[,，、:：;；]|\band\b.{1,20}\b(?:is|are)\b", left + right, re.I)
            and not _MEASURE_REVERSE.search(left + literal + right)
        )
    if obj[1] <= verb[0] and sub[0] >= verb[1]:
        bridge = text[obj[1] : sub[0]]
        if kind in {"up", "down"} and re.fullmatch(
            r"[,， ]*(?:on average[, ]+)?"
            r"(?:rise[sd]?|falls?|increase[sd]?|decrease[sd]?|"
            r"is (?:positively|negatively) (?:related|associated)) (?:with|to) (?:the )?",
            bridge,
            re.I,
        ):
            return True
        return (
            kind in {"depend", "set", "measure", "explain", "sensitive"}
            and len(bridge) <= 55
            and not re.search(r"[,，、;；]", bridge)
            and bool(
                _MEASURE_REVERSE.search(bridge)
                or kind == "sensitive"
                and re.search(r" to |对", bridge)
            )
        )
    if a[1] <= b[0] and b[1] <= verb[0]:
        join = text[a[1] : b[0]]
        return (
            len(join) <= 24
            and verb[0] - b[1] <= 16
            and not re.search(r"[,，、:：;；]", join)
            and bool(_PAIR.search(join))
            and bool(_COMPARE.search(literal))
        )
    if verb[1] <= a[0] <= b[0]:
        bridge = text[verb[0] : b[0]]
        return (
            kind in {"measure", "set", "explain", "predict"}
            and a == obj
            and len(bridge) <= 55
            and bool(_MEASURE_REVERSE.search(bridge))
            and not re.search(r"[,，、:：;；]", bridge)
        )
    return False


def _bind(
    sentence: Statement, paragraph: Normalized, previous: Statement | None = None
) -> Iterator[Argument]:
    shifts = [0, *(m.end() for m in _CLAUSE.finditer(sentence.text)), len(sentence.text)]
    for lo, hi in zip(shifts[:-1], shifts[1:], strict=True):
        clause = sentence.text[lo:hi]
        if not clause.strip() or _NON_EQUITY.search(clause) or _UNFINISHED.match(clause):
            continue
        entities = _entities(clause)
        preceding = (
            _entities(previous.text)
            if previous
            and lo == 0
            and _CARRY.match(clause)
            and len(previous.text) <= 145
            and len(clause) <= 150
            else {}
        )
        all_spans = {a.span for atoms in preceding.values() for a in atoms}
        # Concept aliases can refer to the same words; disjoint entities cannot be resolved by it.
        if all_spans and max(s[0] for s in all_spans) >= min(s[1] for s in all_spans):
            preceding = {}
        start = sentence.start + lo
        for match in _VERB_RE.finditer(clause):
            kind = match.lastgroup
            assert kind is not None
            negated = _NEGATE.search(clause[max(0, match.start() - 22) : match.start()])
            verb = Atom("fail" if negated else kind, (start + match.start(), start + match.end()))
            conditions = _conditions(clause, start)
            for edge in EDGES:
                if verb.key not in edge.verbs and not (negated and kind in edge.verbs):
                    continue
                for obj in entities.get(edge.object, ()):
                    for sub in entities.get(edge.subject, ()):
                        if _connected(clause, sub.span, obj.span, match.span(), kind, cross=False):
                            yield Argument(
                                Atom(sub.key, (start + sub.span[0], start + sub.span[1])),
                                Atom(obj.key, (start + obj.span[0], start + obj.span[1])),
                                verb,
                                edge.use,
                                conditions,
                                sentence,
                                paragraph,
                            )
                    if (
                        previous
                        and not entities.get(edge.subject)
                        and not any(
                            item.span[1] <= match.start()
                            for atoms in entities.values()
                            for item in atoms
                        )
                    ):
                        for sub in preceding.get(edge.subject, ()):
                            if _connected(
                                clause, sub.span, obj.span, match.span(), kind, cross=True
                            ):
                                yield Argument(
                                    Atom(
                                        sub.key,
                                        (
                                            previous.start + sub.span[0],
                                            previous.start + sub.span[1],
                                        ),
                                    ),
                                    Atom(obj.key, (start + obj.span[0], start + obj.span[1])),
                                    verb,
                                    edge.use,
                                    conditions,
                                    sentence,
                                    paragraph,
                                    cross_sentence=True,
                                )


def _framed(
    sentence: Statement, paragraph: Normalized, previous: Statement | None
) -> Iterator[Argument]:
    for frame in FRAMES:
        start = sentence.start
        text = sentence.text
        match = frame.pattern.search(text)
        cross = False
        if not match and previous and _CARRY.match(text) and sentence.end - previous.start <= 190:
            start = previous.start
            text = paragraph.text[start : sentence.end]
            match = frame.pattern.search(text)
            cross = bool(match and start + match.start() < sentence.start < start + match.end())
            if not cross:
                continue
        if match is None or _NON_EQUITY.search(match[0]) or _UNFINISHED.match(text):
            continue
        # Do not bind a frame over a preceding untyped negation.
        if _NEGATE.search(text[max(0, match.start() - 14) : match.start()]):
            continue

        atoms = {
            group: (start + match.start(group), start + match.end(group))
            for group in match.groupdict()
        }
        supporting = tuple(Atom(key, atoms[group]) for group, key in frame.supporting)
        conditions = {a.key: a for a in _conditions(match[0], start + match.start())}
        conditions.update((a.key, a) for a in supporting if a.key in _CONDITIONS)
        yield Argument(
            Atom(frame.subject, atoms["s"]),
            Atom(frame.object, atoms["o"]),
            Atom(frame.verb, atoms["v"]),
            frame.use,
            tuple(conditions.values()),
            sentence,
            paragraph,
            9,
            cross,
            supporting,
        )


@dataclass(frozen=True)
class ProxyMap:
    name: str
    source_fields: frozenset[str]
    daily_fields: tuple[str, ...]
    uses: frozenset[Use]
    en: str
    zh: str


def _proxy(name: str, fields: str, daily: str, uses: tuple[Use, ...], en: str, zh: str) -> ProxyMap:
    assert set(daily.split()) <= set(AVAILABLE_FIELDS)
    return ProxyMap(name, frozenset(fields.split()), tuple(daily.split()), frozenset(uses), en, zh)


_DIAGNOSTICS: tuple[Use, ...] = ("construction", "risk_control", "measurement", "validation")
_PROXIES = (
    _proxy(
        "asynchronous_bars",
        "trade_timestamps",
        "close volume",
        ("validation",),
        "Compare past return dependence with stale daily closes and sparse volume; "
        "daily bars do not identify the timing of each fill.",
        "对照不活跃日期的收盘价和成交量检查收益依赖，不能恢复实际逐笔成交时点。",
    ),
    _proxy(
        "quoted_friction",
        "bid ask realized_transaction_costs",
        "high low amount",
        _DIAGNOSTICS,
        "Screen for broad execution friction using past daily ranges and traded value; "
        "these do not identify quotes or fill costs.",
        "以当时可得的日振幅和成交额筛查广义成交摩擦，不能辨认报价间隔或实际成交代价。",
    ),
    _proxy(
        "trade_impact",
        "signed_trade_sizes trade_prices",
        "close amount",
        _DIAGNOSTICS,
        "Use past price displacement per traded value to screen for illiquidity; daily "
        "bars cannot attribute a move to a particular order.",
        "以过去单位成交额的价格位移筛查不流动性，不将位移归因于具体订单。",
    ),
    _proxy(
        "relative_volatility",
        "source_holdings factor_volatility_forecast market_volatility_forecast",
        "close",
        ("measurement", "risk_control"),
        "Compare trailing risk estimates for an explicit local factor basket and broad "
        "equity basket; neither recovers the source positions or future realized risk.",
        "用已知股票组合与大盘参照的历史收益估算相对风险，不恢复来源持仓，也不用事后实现的波动。",
    ),
    _proxy(
        "market_reference",
        "source_factor_returns source_market_returns",
        "close",
        ("signal", "construction", "risk_control", "measurement", "validation"),
        "Use a historical local equity basket as the common market reference; it does not "
        "recover the original factors or their residuals.",
        "用当时可得的本地股票篮子作共同市场参照，无法重建原因子或原模型的残差。",
    ),
    _proxy(
        "reference_benchmark",
        "source_benchmark_returns",
        "close",
        _DIAGNOSTICS,
        "Use returns of an explicitly defined equity basket as a risk reference; "
        "this cannot recover the source benchmark or its constituents.",
        "用明确构成的股票篮子收益作风险参照，不能恢复原基准或其成分。",
    ),
    _proxy(
        "historical_dependence",
        "source_component_returns source_portfolio_weights expected_returns",
        "close",
        _DIAGNOSTICS,
        "Stress a specified equity basket using historical co-movement; vary estimated "
        "means when relevant, without treating them as known future returns or "
        "recovering original weights.",
        "用历史协动对明示的股票篮子做配置诊断，必要时检验回报估计的扰动；不把估计当未来回报，也不恢复原权重。",
    ),
    _proxy(
        "cap_sort",
        "source_group_membership source_ranking_characteristics source_exposures "
        "source_asset_returns",
        "market_cap close",
        _DIAGNOSTICS,
        "Compare portfolios formed from then-observable capitalization to illustrate the "
        "grouping or regression; the source characteristics and holdings remain unknown.",
        "用当时可知的市值分组演示排序或回归，不声称恢复来源特征与组合成员。",
    ),
    _proxy(
        "historical_inference",
        "source_return_history source_test_statistics",
        "close",
        _DIAGNOSTICS,
        "Assess estimation uncertainty on already observed equity returns, preserving "
        "time dependence when resampling; this does not reproduce the source "
        "population or tests.",
        "用已发生的股票收益诊断估计不确定性，重抽样时保留时间依赖；不能复现出处的总体或检验统计量。",
    ),
    _proxy(
        "dated_equity_features",
        "source_predictor_panel source_training_labels",
        "close amount",
        ("measurement", "validation"),
        "Test the procedure with explicitly dated equity features and synthetic "
        "evaluation windows; this cannot recover the source labels or performance.",
        "用时点清楚的股票特征与自定义评估区间诊断该方法，无法复现原标签或原模型结果。",
    ),
    _proxy(
        "portfolio_friction",
        "source_holdings",
        "close amount turnover",
        ("risk_control", "construction"),
        "Check hypothetical rebalancing against historical traded value and turnover, "
        "without inferring actual holdings, trade timing, or transaction costs.",
        "用已有成交额和换手记录筛查假设换仓的摩擦，不能推知实际持仓、成交时点或费用。",
    ),
    _proxy(
        "horizon_check",
        "source_horizon_observations",
        "close",
        _DIAGNOSTICS,
        "Aggregate historical observations to examine sensitivity to the stated horizon "
        "without recasting the evidence as a daily signal.",
        "聚合过去的观察值以检查原观察尺度的敏感性，不把实证结论改成日频信号。",
    ),
    _proxy(
        "sell_pressure",
        "investor_cost_basis",
        "close turnover",
        ("measurement", "validation"),
        "Use past price moves and turnover to screen for possible sale pressure; neither "
        "reveals investors' cost bases nor verifies behavior by gain or loss.",
        "对照前期价格变化和换手筛查可能的卖压，不能识别账户成本或验证按盈亏分层的行为。",
    ),
)
_UNAVAILABLE = {
    "source_external_series": r"\bGDP\b|宏观经济因子|宏观经济变量|macroeconomic series",
    "point_in_time_financial_statements": r"财报|财务报表|账面市值比|市净率|盈余动量|"
    r"fundamental data|accounting data|book.to.market|earnings surprises?",
    "option_quotes": r"期权|隐含(?:波动率|偏度)|\boptions?\b|implied volatility|implied skew",
    "order_level_events": r"逐笔|盘口深度|订单簿|订单身份|tick.by.tick|order book|"
    r"market depth|order identities",
    "investor_cost_basis": r"账户成本|持仓成本|未实现盈利|investor cost bases?|holding costs?",
    "funding_constraints": r"融资约束|融资难|卖空限制|funding constraints?|margin constraints?",
    "survey_responses": r"调查问卷|调查结果|survey responses?|questionnaires?",
    "source_intraday_series": r"日内高频|分钟频率|分钟数据|分钟收益|"
    r"intraday data|minute bars|hourly returns",
    "future_realizations": r"事后实现|未来实现(?:的)?波动率|future realized|look.ahead",
}
_OFF_HORIZON = re.compile(
    r"每月|按月|月度|月频|月末|月均|月平均|周频|每周|季度|每年|年平均|年频|"
    r"\b(?:monthly|weekly|quarterly|annually|annual(?:ized)?|yearly|month[- ]end)\b",
    re.I,
)
_LOOKAHEAD_INPUT = re.compile(
    r"(?:使用|用|依据|基于|根据|按)(?:事后|未来|后验|下一(?:期|天|日)|次日)"
    r".{0,10}(?:信息|回报|收益|波动|数据)|"
    r"\b(?:us(?:e|es|ing)|based on|sort\w* by|rank\w* by)\s+(?:the\s+)?"
    r"(?:future|later|next[- ](?:day|period)'?s?|subsequently realized)\s+"
    r"(?:returns?|data|information|volatility)",
    re.I,
)
_GROUPED = re.compile(r"组内|每组|每个组合|within (?:each|the) (?:group|leg|portfolio)", re.I)


@dataclass(frozen=True)
class Transfer:
    tier: Transferability
    fields: tuple[str, ...]
    missing: tuple[str, ...]
    proxies: tuple[ProxyMap, ...]


def _assess(argument: Argument) -> Transfer:
    s, o, v = argument.subject.key, argument.object.key, argument.verb.key
    keys = {s, o, *(a.key for a in argument.supporting if a.key in CONCEPTS)}
    fields = {field for key in keys for field in CONCEPTS[key].fields}
    if v == "relative_forecast":
        fields.discard("source_holdings")
    if v == "gain_loss_flip" or {a.key for a in argument.conditions} & {"gains", "losses"}:
        fields.add("investor_cost_basis")
    # Narrow field checks to the evidence clause, not unrelated arguments elsewhere in the block.
    start = min(argument.subject.span[0], argument.object.span[0], argument.verb.span[0])
    end = max(argument.subject.span[1], argument.object.span[1], argument.verb.span[1])
    sentence = argument.sentence
    context = argument.paragraph.text
    lo = max(sentence.start, start - 65)
    hi = min(sentence.end, end + 44)
    window = context[lo:hi]
    for field, pattern in _UNAVAILABLE.items():
        if re.search(pattern, window, re.I):
            fields.add(field)
    if _LOOKAHEAD_INPUT.search(window):
        fields.add("future_realizations")
    if _OFF_HORIZON.search(window) or any(a.key == "monthly" for a in argument.conditions):
        fields.add("source_horizon_observations")
    if any(a.key == "earnings_control" for a in argument.conditions):
        fields.add("point_in_time_financial_statements")
    if v == "informed_branch" or any(a.key.startswith("informed_") for a in argument.conditions):
        fields.add("informed_order_identity")
    if s in {"size", "cap_weight"} and o == "weights":
        fields.discard("source_portfolio_weights")
        if _GROUPED.search(window) or v == "cap_weighted_groups":
            fields.add("source_group_membership")
    if v == "equal_risk":
        fields.discard("source_portfolio_weights")
    if v == "momentum_vol_target":
        fields.add("source_component_returns")
    if v == "tangent_mix":
        fields.add("risk_free_rate")
    if v == "activity_impact_gap":
        fields.update({"close", "amount"})
        fields.difference_update({"signed_trade_sizes", "trade_prices"})
    if v == "size_long_short":
        fields.add("source_group_membership")
    if v == "turnover_incomplete" and _OFF_HORIZON.search(context[sentence.start : sentence.end]):
        fields.add("source_horizon_observations")
    if v == "dependent_imputation":
        fields.add("source_predictor_panel")
    if v == "within_leg_weights":
        fields.discard("source_ranking_characteristics")
    if v == "repeated_alpha_selection":
        fields.discard("source_training_design")
    if v == "residual_long_short":
        fields.add("source_group_membership")
    if v == "after_cost_return" and re.search(r"因子|factors?", window, re.I):
        fields.add("source_factor_returns")
    if v == "cost_components":
        # The argument decomposes costs; it does not claim to measure the full amount.
        fields.discard("realized_transaction_costs")
    if v in {"size_groups", "allocate_low_vol"}:
        fields.discard("source_group_membership")
    if v == "impact_ratio":
        fields.add("close")
        fields.difference_update({"signed_trade_sizes", "trade_prices"})
    if s == "spread" and o == "cost" and v in {"measure", "reflect"}:
        fields.discard("realized_transaction_costs")
    if not fields:
        fields.add("source_measurements")
    missing = fields.difference(AVAILABLE_FIELDS)
    uncovered = set(missing)
    proxies = []
    for proxy in _PROXIES:
        if (
            argument.use in proxy.uses
            and proxy.source_fields & uncovered
            and not (proxy.name == "sell_pressure" and v == "gain_loss_flip")
            and not (proxy.name == "relative_volatility" and v != "relative_forecast")
            and not (
                proxy.name == "portfolio_friction"
                and argument.use == "construction"
                and v != "rebalancing_condition"
            )
        ):
            proxies.append(proxy)
            uncovered -= proxy.source_fields
    if (
        uncovered
        or v in {"absent", "fail"}
        and not missing
        or (s == "inverse_vol" and not argument.conditions)
    ):
        tier = Transferability.NON_TRANSFERABLE
    elif missing:
        tier = Transferability.PROXYABLE
    else:
        tier = Transferability.DIRECT
    return Transfer(tier, tuple(sorted(fields)), tuple(sorted(missing)), tuple(proxies))


_RELATIONS = {
    "up": ("The account links {s} to greater {o}.", "文中将{s}与更高的{o}联系起来。"),
    "down": ("The account links {s} to weaker {o}.", "文中将{s}与较弱的{o}联系起来。"),
    "predict": ("The proposed predictor of {o} is {s}.", "文中提出以{s}预判{o}。"),
    "reverse": (
        "The account links {s} to a subsequent offset in {o}.",
        "文中将{s}与随后抵消前期变动的{o}联系起来。",
    ),
    "persist": (
        "For {s}, the relative advantage in {o} carries forward in the stated comparison.",
        "在文中的比较口径下，{s}的{o}优势继续维持。",
    ),
    "absent": (
        "The passage does not establish the stated link between {s} and {o}.",
        "该段并未确认{s}与{o}之间的所述关系。",
    ),
    "fail": (
        "The source identifies a limitation: {s} is insufficient to establish {o}.",
        "文中的局限是{s}不足以确认{o}。",
    ),
    "explain": (
        "The passage proposes {s} as an explanation for {o}.",
        "文中把{s}作为{o}的候选解释。",
    ),
    "lead": (
        "In the proposed mechanism, {s} can bring about {o}.",
        "按文中的解释，{s}可能引起{o}。",
    ),
    "delay": ("In the stated setting, {s} can slow {o}.", "在所述情形下，{s}可能延缓{o}。"),
    "measure": ("The method evaluates {o} using {s}.", "该方法用{s}来估量{o}。"),
    "reflect": ("The source treats {s} as an indicator of {o}.", "文中将{s}作为{o}的观察指标。"),
    "confirm": (
        "Changes in {s} corroborate {o} in the stated comparison.",
        "文中用{s}的变化来印证{o}。",
    ),
    "diverge": (
        "The source examines the divergence of {s} from {o}.",
        "文中考察{s}和{o}不一致的情形。",
    ),
    "depend": ("The passage links {o} to its dependence on {s}.", "该段指出{o}取决于{s}。"),
    "set": ("The procedure uses {s} to determine {o}.", "该过程用{s}确定{o}。"),
    "equal": ("The stated comparison equates {s} and {o}.", "在所述比较中，{s}和{o}等价。"),
    "sensitive": (
        "Small input errors in {s} can materially perturb {o}.",
        "{s}的输入稍有偏误，{o}就可能明显变化。",
    ),
    "preserve": ("The method uses {s} to retain {o}.", "这种方法用{s}保留{o}。"),
    "hide": (
        "Under {s}, outsiders do not fully observe {o}.",
        "在{s}中，外部参与者不能完整看到{o}。",
    ),
    "paradox": (
        "The reported cross-section links greater {s} to lower {o}, contrary to the "
        "prediction of no risk premium.",
        "尽管理论并不要求剩余风险获得补偿，文中横截面的{s}却与较低的{o}并存。",
    ),
    "gain_loss_flip": (
        "The proposed behavior links greater {s} to lower {o} among investors with "
        "losses, but to higher returns among those with gains.",
        "作者的行为解释区分浮亏与浮盈：{s}在浮亏时对应较低{o}，在浮盈时则对应较高回报。",
    ),
    "relative_forecast": (
        "The gauge of {o} compares {s} with broad-market risk forecasts to separate "
        "factor turbulence from market-wide moves.",
        "文中比较{s}和全市场的波动预测来衡量{o}，以区分风格不稳与大盘震荡。",
    ),
    "equal_risk": (
        "The objective of {s} is to equalize {o}, rather than the amount invested in each holding.",
        "{s}要均衡{o}，不是把资金等额分配给各个成分。",
    ),
    "conditional_equal": (
        "With equal correlations across asset pairs, {s} can implement {o}.",
        "资产之间的相关程度一致时，{s}才可作为{o}的简化方式。",
    ),
    "informed_branch": (
        "With more informed trading, the source reports stronger {o}; when such trading "
        "is less likely, it finds no clear continuation.",
        "文中指出知情交易可能性较大时{o}较强，较小时并未见到明显的价格延续。",
    ),
    "volume_decline": (
        "The author treats {o} accompanied by resilient {s} as a bearish indication, not "
        "a certain decline.",
        "文中把{o}而{s}没有收缩视为偏弱迹象，而非继续下跌的保证。",
    ),
    "erode_after_cost": (
        "Ignoring {s} can make {o} look stronger than achievable after execution.",
        "忽略{s}可能使{o}高于扣除实际成交代价后的结果。",
    ),
    "impact_ratio": (
        "Relative to {s}, {o} gauges how much prices move for the trading activity observed.",
        "该度量把{o}与{s}放在一起，衡量一定成交规模伴随的价格移动。",
    ),
    "allocate_low_vol": (
        "The rule prefers stocks with steadier past returns when establishing {o}.",
        "组建股票组合时，所述方法优先纳入历史回报较平稳的成分。",
    ),
    "size_compare": (
        "The reported size pattern favors {s} over {o}.",
        "文中描述的规模表现差异是{s}好于{o}。",
    ),
    "size_groups": (
        "The method groups equities by {s}; it does not assert that any group earns more.",
        "该做法按{s}划分股票组别，并不说明哪一组回报更高。",
    ),
    "lead_lag": (
        "The document describes {s} leading {o}, without evidence for the reverse ordering.",
        "文中报告{s}领先于{o}，没有发现相反顺序同样成立。",
    ),
    "sort_contamination": (
        "A sorting rule can leave residual {o}; the source warns against treating its "
        "returns as isolated.",
        "排序并不能完全去除其他因子的敏感度，不宜把结果视作单一因子的回报。",
    ),
    "cross_loadings": (
        "Compare returns across securities using their estimated factor sensitivities as "
        "explanatory inputs.",
        "将已估计的因子敏感度作为解释项，在同一时点比较各证券回报。",
    ),
    "alpha_intercept": (
        "The fitted constant estimates {o} under the specified return model.",
        "在指定的收益模型下，回归中的常数项用于估量未获解释的定价偏差。",
    ),
    "serial_inference": (
        "Use {s} rather than an independence-based calculation for {o}.",
        "以考虑时序依赖的方式修正{o}，而不是默认各项观测独立。",
    ),
    "factor_residual": (
        "The regression remainder serves to separate a factor component from shared variation.",
        "利用回归未能解释的部分，将因子的独有成分与共同波动分开。",
    ),
    "joint_risk": (
        "The estimate of {o} combines positioning with the degree to which the components "
        "move together.",
        "{o}既取决于成分的配置规模，也取决于彼此的{s}。",
    ),
    "shrink_residual": (
        "Apply {s} when estimating {o}, not to redefine it as total portfolio volatility.",
        "用收缩手段估算{o}，并未将其等同于总体波动。",
    ),
    "industry_control": (
        "Constrain {s} to reduce sector effects in the portfolio or measure.",
        "限制{s}以降低行业差异对组合或指标的影响。",
    ),
    "neutral_capital": (
        "Capital neutrality matches the dollar amounts of {o}, not their risk contributions.",
        "所述约束让{o}投入的金额相同，不要求风险贡献相同。",
    ),
    "lag_covariance": (
        "Compute {s} before the period used to estimate {o}; the timing keeps grouping "
        "separate from risk estimation.",
        "在估计{o}的区间开始前确定{s}，将分组资料与风险估计期分开。",
    ),
    "dependent_imputation": (
        "The justification for {o} depends on evidence of {s}.",
        "为{o}辩护需要有{s}的证据。",
    ),
    "invalid_instrument": (
        "An instrument correlated with omitted variation does not establish {o}.",
        "工具变量与遗漏变化有关时，并不足以完成{o}。",
    ),
    "survey_measure": (
        "The sentiment gauge aggregates reported opinions, not price action.",
        "该情绪量度综合外部参与者的观点，而不是从价格波动推知意见。",
    ),
    "position_smoothing": (
        "Risk based on {s} can be smoother than a calculation using {o}.",
        "以{s}估量的风险可能比只用当期配置更平稳。",
    ),
    "purge_overlap": (
        "Remove training records whose outcome intervals overlap the validation interval.",
        "剔除结果观测期与验证时期交叠的训练记录。",
    ),
    "reduce_dimension": (
        "The method uses {s} to describe the inputs with fewer common dimensions.",
        "文中用{s}把多个输入的共同变动归纳到更少维度。",
    ),
    "add_external": (
        "The model adds {o} rather than using only lags of the modeled series.",
        "模型还引入{o}，不只使用被解释序列的滞后值。",
    ),
    "turnover_cost": (
        "Less frequent {s} can limit {o}; this is an implementation constraint.",
        "降低换仓强度可约束{o}，这是实施条件而非回报信号。",
    ),
    "momentum_vol_target": (
        "The study reports improved {s} performance after sizing positions to a risk target.",
        "文中的结果是在仓位受目标风险约束后，价格延续策略的表现有所改善。",
    ),
    "geometric_drag": (
        "Greater {s} can pull compounded growth below what the arithmetic mean suggests.",
        "{s}会让实际复合增长低于简单平均回报给出的印象。",
    ),
    "after_cost_return": (
        "The performance comparison deteriorates once {s} are included.",
        "计入{s}后，原来的表现比较变弱。",
    ),
    "rebalance_optimization": (
        "The revised execution approach lowered turnover together with {o}.",
        "文中调整执行方式后，换手和{o}一同下降。",
    ),
    "robust_tails": (
        "Use {s} to make inference less vulnerable to {o} in the observed returns.",
        "用{s}降低回报极端值对估计结果的影响。",
    ),
    "rolling_covariance": (
        "Estimate co-movement for {o} using prior return observations.",
        "从以往回报估量成分协动，供{o}使用。",
    ),
    "concentrated_tails": (
        "The note warns that {s} can amplify {o}.",
        "文中提醒{s}可能放大{o}造成的损失。",
    ),
    "exposure_weights": (
        "Position sizing depends on {s} as well as firm capitalization.",
        "配置规模同时反映{s}和股票市值。",
    ),
    "rolling_style": (
        "With {s}, estimate changes in {o} to diagnose style drift.",
        "从{s}估量{o}的变化，用于检查风格漂移。",
    ),
    "joint_exposures": (
        "The source relates {o} to the exposures, volatilities and dependence of its return "
        "drivers.",
        "{o}取决于各收益源的敞口、波动程度和相互关系。",
    ),
    "source_risk_share": (
        "Larger fluctuations in a return source can magnify its risk impact; exposure controls "
        "the sign.",
        "收益源波动增强会放大其风险作用，作用的符号还取决于组合暴露。",
    ),
    "risk_appetite": (
        "The indicator uses the rank relation of factor returns to {s} to diagnose {o}.",
        "该指标用因子收益和{s}之间的秩关联诊断{o}。",
    ),
    "market_removal": (
        "Measure the equity return that remains after removing the common market movement.",
        "从个股回报中扣去共同的市场变动，再检视剩余部分。",
    ),
    "industry_hedge": (
        "The proposed hedge pairs long industry positions with an offsetting broad-market "
        "exposure.",
        "所述对冲持有行业头寸，并用方向相反的全市场暴露作抵消。",
    ),
    "cost_components": (
        "The source distinguishes explicit execution charges from implicit displacement of prices.",
        "这一区分把显性成交费用与交易引起的隐性价格偏移分开。",
    ),
    "tangent_mix": (
        "The described allocation combines the maximum risk-adjusted risky basket with a "
        "cash-like leg.",
        "所述配置由风险调整后最优的风险组合与近似现金的一端搭配。",
    ),
    "dealer_asymmetry": (
        "The prospect of losing to better-informed orders can deter dealers from supplying "
        "liquidity.",
        "与信息占优的交易方成交可能造成损失，做市商因此可能不愿提供流动性。",
    ),
    "sentiment_contrarian": (
        "The source proposes interpreting {s} against the crowd, not extrapolating it.",
        "文中把{s}作为反向观察，而非顺着一致预期外推。",
    ),
    "expectation_asymmetry": (
        "The proposed expectations mechanism gives cheap equities and expensive ones opposite "
        "price responses.",
        "按文中的预期差解释，便宜股票与昂贵股票的价格反应方向相反。",
    ),
    "prior_return_reversal": (
        "The reported short-run reversal links earlier gains with softer subsequent equity "
        "returns.",
        "所述短期反转是前一段回报较强时，其后的股票回报反而较弱。",
    ),
    "rebound_after_overreaction": (
        "The explanation links excessive reactions to news with a later rebound in prices.",
        "文中把消息引起的反应过度与后续股价回补联系起来。",
    ),
    "turnover_incomplete": (
        "The author treats {s} as an activity measure that misses other aspects of {o}.",
        "文中只把{s}当作成交活跃程度的观察量，不能全面代表{o}。",
    ),
    "activity_impact_gap": (
        "Active turnover can coexist with large price displacement on execution.",
        "成交虽然活跃，交易仍可能引起较大价格位移；单看换手会漏掉这种摩擦。",
    ),
    "quote_immediacy": (
        "The author uses {s} to gauge the expense of trading without waiting.",
        "文中借助盘口报价间隔判断不等待就成交的代价。",
    ),
    "conditional_momentum": (
        "The reported momentum return weakens after accounting for size and low-volatility "
        "exposures.",
        "在扣除规模与低波动风格影响之后，文中报告的动量额外回报减弱。",
    ),
    "size_long_short": (
        "The size return compares a long small-cap leg with a short large-cap leg.",
        "规模组合用小盘多头与大盘空头形成回报对比。",
    ),
    "specification_size": (
        "Under model misspecification, the author argues that {s} varies inversely with {o}.",
        "当定价模型设定有误时，文中指出{s}与{o}可能反向变化。",
    ),
    "ex_ante_validation": (
        "The source warns that errors in {s} can undermine portfolio performance.",
        "文中提醒{s}出错可能损害组合表现。",
    ),
    "nested_risk": (
        "The portfolio objective balances risk contributions, not position values.",
        "该配置均衡各成分贡献的风险，而不是持仓金额。",
    ),
    "sharpe_sampling": (
        "A volatile asset can appear better on risk-adjusted performance in a single backtest.",
        "单次历史检验可能给高波动资产更好的风险调整业绩。",
    ),
    "dependence_share": (
        "A return driver's risk contribution varies with its exposure and connections to other "
        "drivers.",
        "收益源的风险贡献随组合暴露和它与其他收益源的关系而变。",
    ),
    "joint_constraints": (
        "The construction balances factor exposure against tradability constraints such as "
        "turnover.",
        "组合构建在因子敏感度之外，还对换手等可交易性条件施加约束。",
    ),
    "range_decomposition": (
        "The observed price range mixes changes in underlying value with the gap between quotes.",
        "高低价格之间的幅度同时含有价值变动和盘口报价间隔。",
    ),
    "trade_timing_bias": (
        "Uneven trading times can make consecutive observed returns appear negatively dependent.",
        "成交时点不一致可使相邻的观测回报呈现反向依赖。",
    ),
    "volume_price_friction": (
        "A large price move on light trading is evidence of limited depth in the source measure.",
        "少量成交便伴随较大价格移动，在所述量度中表示市场承接能力弱。",
    ),
    "quote_tick": (
        "A coarse quote grid can keep the distance between buy and sell quotes wide.",
        "报价刻度过粗时，买卖报价之间可能保持较大间隔。",
    ),
    "within_leg_weights": (
        "The construction gives equal weights within each side after the groups are defined.",
        "先确定多空组，再在每一端内部等额分配。",
    ),
    "rolling_coefficients": (
        "The forecast averages previously estimated coefficients to reduce reliance on one fit.",
        "该预测参考多期已估系数的平均，而不是只使用一次拟合结果。",
    ),
    "residual_long_short": (
        "The construction compares a long low-residual-risk group against "
        "high-residual-risk shorts.",
        "该组合多头配置剩余波动较小的股票组，空头配置剩余波动较大的组。",
    ),
    "rebalancing_condition": (
        "The equal-capital allocation is proposed for investors able to rebalance.",
        "等额配置建议受能否换仓这一条件限制。",
    ),
    "random_blocks": (
        "The resampling procedure draws indices for intact groups "
        "rather than drawing individual observations.",
        "重样本按整组索引随机抽取，而不是逐个抽取观测。",
    ),
    "block_bias": (
        "The comparison finds larger estimation bias for naive resampling "
        "than for the nested-block method.",
        "文中的方法比较发现，朴素重抽样的估计偏差大于嵌套区块方法。",
    ),
    "cap_weighted_groups": (
        "The composition uses company size to set weights within each previously defined group.",
        "按公司规模确定各组内部的配置权重，不由此判断原来的入组条件。",
    ),
    "repeated_alpha_selection": (
        "Repeatedly screening candidates against the same evaluation period can "
        "bias the reported results.",
        "对同一评估区间反复筛选候选，会让最终报告的表现产生偏差。",
    ),
    "price_based_momentum": (
        "The momentum argument uses prior prices to inform expectations about "
        "later equity performance.",
        "该动量论点用较早的价格表现判断之后的股票表现。",
    ),
    "momentum_quality": (
        "The observed advantage of momentum is weaker for stocks with more uneven price paths.",
        "在价格路径不够平稳的股票中，文中观察到的动量优势较弱。",
    ),
    "marginal_risk": (
        "Risk allocation considers contribution to whole-portfolio volatility as "
        "well as standalone risk.",
        "风险分配同时考虑个体的波动和它对组合整体波动的贡献。",
    ),
    "stabilized_optimization": (
        "Constraining estimates of returns and co-movement can reduce sampling "
        "error in allocation.",
        "约束预期回报和协动的估计，可减轻配置受抽样误差的影响。",
    ),
    "behavior_alternatives": (
        "The source contrasts two explanations of momentum: reacting too strongly "
        "or too weakly to news.",
        "文中对照价格延续的两种解释：对信息反应过强或不足。",
    ),
    "precision_regularization": (
        "The method limits flexibility when estimating the inverse of the return "
        "covariance matrix.",
        "估计收益协方差的逆矩阵时，该方法限制估计的自由度。",
    ),
    "overfit_diagnostic": (
        "Fitting past noise can degrade prediction on observations withheld from model fitting.",
        "对既有噪声拟合过深，会削弱模型在未参与训练的观测上的预测表现。",
    ),
    "covariance_estimator": (
        "The method estimates quoted trading friction from dependence between "
        "nearby changes in prices.",
        "所述方法从相邻价格变动的依赖估量报价摩擦。",
    ),
    "serial_test": (
        "The result of the joint test supports non-independent movements in the return sequence.",
        "联合检验的结果支持收益序列的变动并非彼此独立。",
    ),
    "complexity_penalty": (
        "Penalizing added model flexibility is part of this shrinkage approach.",
        "该收缩方法让过于灵活的模型承担额外代价。",
    ),
    "benchmark_risk": (
        "Trying to outperform a reference does not remove exposure to the "
        "reference's own fluctuations.",
        "试图胜过基准并不会消除基准本身的波动所带来的风险。",
    ),
    "joint_factor_fit": (
        "The fit estimates common factor performance and stock-specific variability together.",
        "所述拟合同时估量共同因子表现和个股剩余波动。",
    ),
}
_USE_NAMES: dict[Use, tuple[str, str]] = {
    "signal": ("", ""),
    "measurement": ("Measurement: ", "度量："),
    "construction": ("Construction: ", "组合构建："),
    "risk_control": ("Risk check: ", "风险约束："),
    "validation": ("Diagnostic: ", "检验："),
}


def _render(argument: Argument, transfer: Transfer, raw: str) -> Annotation:
    chinese = len(re.findall(_HAN, argument.sentence.text)) >= 4
    lang = int(chinese)
    s, o = CONCEPTS[argument.subject.key], CONCEPTS[argument.object.key]
    relation = argument.verb.key
    rendered = _RELATIONS[relation][lang]
    if (
        argument.subject.key == "sort"
        and argument.object.key == "returns"
        and relation
        in {
            "measure",
            "set",
        }
    ):
        rendered = (
            "文中比较按特征分组形成的组合回报。"
            if chinese
            else "Evaluate the returns of portfolios formed by sorting on a characteristic."
        )
    summary = _USE_NAMES[argument.use][lang] + rendered.format(
        s=s.zh if chinese else s.en,
        o=o.zh if chinese else o.en,
    )
    regimes = [
        _CONDITIONS[a.key][2] if chinese else _CONDITIONS[a.key][1] for a in argument.conditions
    ]
    failures = []
    if relation in {"absent", "fail"}:
        failures.append(
            "不宜将所述关系视为已证实。" if chinese else "Do not treat this link as established."
        )
    elif relation == "conditional_equal":
        failures.append(
            "各对资产相关程度不同，简化配置未必均摊风险。"
            if chinese
            else "Unequal pairwise correlations can break risk balance."
        )
    if "source_horizon_observations" in transfer.missing:
        failures.append(
            "不可将出处频率的结论直接移作日频信号。"
            if chinese
            else "The reported horizon is not interchangeable with daily signals."
        )
    if relation == "gain_loss_flip":
        failures.append(
            "混合盈亏两组会遮蔽关系的方向差异。"
            if chinese
            else "Pooling gain and loss groups hides the change in direction."
        )
    hints = (
        [
            ("构建者推断：" + p.zh if chinese else "Builder inference: " + p.en)
            for p in transfer.proxies
        ]
        if transfer.tier == Transferability.PROXYABLE
        else []
    )
    formula_lines = [line for line in raw.splitlines() if _FORMULA.search(line)]
    is_formula = bool(_FORMULA.search(raw))
    return Annotation(
        factor_family=s.family,
        transferability=transfer.tier,
        required_fields=list(transfer.fields),
        unimplementable_fields=list(transfer.missing),
        proxy_hints=hints,
        decay_symptoms=[],
        has_formula=is_formula,
        is_formula_list=is_formula and sum(map(len, formula_lines)) * 2 > len(raw),
        mechanism_summary=summary,
        applicable_regimes=regimes,
        failure_modes=failures,
    )


def _score(argument: Argument) -> tuple[int, int, int, int]:
    strong = argument.verb.key in {"down", "up", "fail", "absent", "delay", "preserve"}
    specificity = sum(
        1
        for a in (argument.subject, argument.object)
        if a.key not in {"returns", "price", "vol", "liquidity", "risk", "performance"}
    )
    merit = argument.priority + 2 * strong + specificity + min(2, len(argument.conditions))
    evidence = (argument.subject, argument.object, argument.verb)
    first = min(a.span[0] for a in evidence)
    last = max(a.span[1] for a in evidence)
    return merit, -(last - first), sum(a.span[1] - a.span[0] for a in evidence), -first


def extract_local_v2(
    raw: str, source: dict[str, Any], audit: dict[str, Any] | None = None
) -> Annotation | None:
    for key in ("book", "chapter"):
        label = ud.normalize("NFKC", str(source.get(key, "")))
        if _FORMULA.search(label) or re.search(r"\x60|~~~|\d+(?:\.\d+)?%", label):
            if audit is not None:
                audit["reject_reason"] = "unsafe_source_label"
            raise UnsafeAnnotation("Source label contains a formula, code, or exact rate")
    candidates: list[Argument] = []
    previous: Statement | None = None
    saw_prose = False
    for sentence, paragraph in _statements(_normalize(raw), source):
        saw_prose = True
        if previous and previous.paragraph != sentence.paragraph:
            previous = None
        candidates.extend(_framed(sentence, paragraph, previous))
        candidates.extend(_bind(sentence, paragraph, previous))
        previous = sentence
    if not candidates:
        if audit is not None:
            audit["reject_reason"] = "insufficient_argument" if saw_prose else "structural_noise"
        return None

    argument = max(candidates, key=_score)
    transfer = _assess(argument)
    if audit is not None:

        def span(a: Atom) -> dict[str, Any]:
            return {"id": a.key, "span": list(argument.paragraph.span(*a.span))}

        audit.update(
            use_kind=argument.use,
            cross_sentence=argument.cross_sentence,
            evidence={
                "primary_concept": span(argument.subject),
                "outcome": span(argument.object),
                "relation": span(argument.verb),
                "conditions": [span(a) for a in argument.conditions],
                "supporting": [span(a) for a in argument.supporting],
            },
            proxies=[
                {"id": p.name, "available_fields": list(p.daily_fields)}
                for p in transfer.proxies
                if transfer.tier == Transferability.PROXYABLE
            ],
        )
    try:
        return validate_annotation(_render(argument, transfer, raw), source_text=raw, strict=True)
    except UnsafeAnnotation:
        if audit is not None:
            audit["reject_reason"] = "unsafe_annotation"
        raise
