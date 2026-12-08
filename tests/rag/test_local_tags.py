import pytest

from bookalpha.rag.local_tags import NoMechanism, annotate_local, annotate_local_v2
from bookalpha.rag.providers import UnsafeAnnotation, validate_annotation


@pytest.mark.parametrize(
    ("text", "family", "tier"),
    [
        ("Past winners continue to outperform in equity markets.", "momentum", "direct"),
        ("Stock prices rebound after investors overreact to news.", "reversal", "direct"),
        ("股票买卖价差扩大时，市场交易成本增加。", "liquidity", "proxyable"),
        ("市场成交量伴随价格变化，可以验证趋势。", "volume_price", "direct"),
        ("Kurtosis shows extreme stock returns in the tails.", "higher_moment", "direct"),
        ("Realized volatility measures uncertainty in stock prices.", "volatility", "direct"),
        ("财报公告信息影响股票的后续定价。", "structure", "non_transferable"),
        ("价格涨跌幅限制延迟了市场价格发现。", "structure", "direct"),
        ("Control industry exposure to isolate stock returns.", "risk_control", "direct"),
        (
            "There is no evidence past winners continue to outperform in stock returns.",
            "momentum",
            "non_transferable",
        ),
    ],
)
def test_bilingual_rules_respect_direction_and_available_fields(text, family, tier):
    audit = {}
    card = annotate_local(text, {"book": "Synthetic"}, audit=audit)
    assert card == annotate_local(text, {"book": "Synthetic"})
    assert (card.factor_family, card.transferability) == (family, tier)
    assert card.decay_symptoms == [] and card.mechanism_summary not in text
    assert bool(card.proxy_hints) == (tier == "proxyable")
    assert audit["rule_id"] and audit["match_length"] > 0


@pytest.mark.parametrize(
    "text",
    [
        "Momentum. Stock markets. Trading and returns.",
        "Momentum: stock market continuation ............. 3",
        "```text\npast winners continue to outperform in stock markets\n```",
        "| Stock market momentum | returns continue |",
        "Footnote: Past winners continue to outperform in stock returns.",
    ],
)
def test_isolates_ungrounded_or_nonprose_inputs(text):
    with pytest.raises(NoMechanism):
        annotate_local(text, {})


def test_flags_formula_list_and_rejects_copied_summary_or_equation():
    sentence = "Past winners continue to outperform other stocks across multiple trading periods."
    source = sentence + "\n\n$$\n" + ("f = a + b\n" * 30) + "$$"
    card = annotate_local(source, {})
    assert card.has_formula and card.is_formula_list
    for summary in (sentence, "x = a + b"):
        with pytest.raises(UnsafeAnnotation):
            validate_annotation(
                card.model_copy(update={"mechanism_summary": summary}), source_text=source
            )


def test_v2_binds_direction_and_inputs_instead_of_reusing_one_family_summary():
    raw = "Idiosyncratic volatility is negatively related to expected returns."
    audit = {}
    card = annotate_local_v2(raw, {"chapter": "Risk"}, audit=audit)
    other = annotate_local_v2(raw.replace("negatively", "positively"), {})
    assert card.factor_family == other.factor_family == "volatility"
    assert card.transferability == "proxyable"
    assert card.unimplementable_fields == ["source_factor_returns"]
    assert "weaker expected returns" in card.mechanism_summary
    assert "greater expected returns" in other.mechanism_summary
    assert card.proxy_hints[0].startswith("Builder inference:")
    for key, expected in (
        ("primary_concept", "Idiosyncratic volatility"),
        ("outcome", "expected returns"),
        ("relation", "negatively related"),
    ):
        start, stop = audit["evidence"][key]["span"]
        assert raw[start:stop] == expected
    assert audit["use_kind"] == "signal"


@pytest.mark.parametrize("hyphen", ["-", "\u00ad", "\u2011"])
def test_v2_joins_folded_words_and_preserves_original_coordinates(hyphen):
    raw = f"Idiosyncratic vola{hyphen}\ntility is negatively related to expected returns."
    audit = {}
    card = annotate_local_v2(raw, {}, audit=audit)
    assert "stock-specific variability" in card.mechanism_summary
    start, stop = audit["evidence"]["primary_concept"]["span"]
    assert raw[start:stop] == f"Idiosyncratic vola{hyphen}\ntility"


def test_v2_binds_two_conditions_and_alternating_directions():
    card = annotate_local_v2(
        "当持仓浮亏时，波动率和预期收益率呈负相关；而浮盈时，波动率和预期收益率呈现正相关。",
        {},
    )
    assert card.transferability == "non_transferable"
    assert "investor_cost_basis" in card.unimplementable_fields
    assert len(card.applicable_regimes) == 2
    assert "浮亏时对应较低" in card.mechanism_summary
    assert "浮盈时则对应较高" in card.mechanism_summary


def test_v2_links_only_an_unambiguous_adjacent_referent():
    raw = "Consider share turnover. This measure reflects liquidity."
    audit = {}
    card = annotate_local_v2(raw, {}, audit=audit)
    assert card.transferability == "direct"
    assert audit["cross_sentence"] is True
    for separation in (
        "\n\n",
        "\n| signed | table |\n",
        "\n" + chr(96) * 3 + "\ncode\n" + chr(96) * 3 + "\n",
    ):
        with pytest.raises(NoMechanism):
            annotate_local_v2(raw.replace(". ", "." + separation, 1), {})
    with pytest.raises(NoMechanism):
        annotate_local_v2(raw.replace("turnover", "turnover and price impact"), {})


@pytest.mark.parametrize(
    "raw",
    [
        "Share turnover indicates liquidity ........... 48",
        "Figure 4: Share turnover reflects liquidity",
        "Jones, M. (2019). Share turnover predicts returns. Journal of Finance 6, 32–40.",
        "Volatility, momentum, and turnover are discussed; higher returns occur elsewhere.",
        "Share turnover. The book reviews cases. This reflects liquidity.",
        "| share turnover predicts returns | result |",
        r"$$ x = y + z $$",
    ],
)
def test_v2_quarantines_noise_and_unbound_topics(raw):
    with pytest.raises(NoMechanism):
        annotate_local_v2(raw, {})


def test_v2_retains_formula_adjacent_prose_in_long_epub_section():
    source = {"chapter": "Bibliography", "page": None, "epub_location": {"block": 508}}
    raw = "An unrelated publication note.\n\n" * 50 + (
        r"$x = y$; The gap between quotes is a separate issue. "
        "Bid-ask spreads reflect trading costs."
    )
    card = annotate_local_v2(raw, source)
    assert card.has_formula and card.transferability == "proxyable"
    assert set(card.unimplementable_fields) == {"bid", "ask"}
    assert "daily ranges" in card.proxy_hints[0]


def test_v2_negated_and_non_daily_claims_are_not_direct_signals():
    raw = "Share turnover cannot predict returns."
    card = annotate_local_v2(raw, {})
    assert card.transferability == "non_transferable" and "insufficient" in card.mechanism_summary
    assert card.failure_modes
    raw = "Monthly share turnover predicts stock returns."
    card = annotate_local_v2(raw, {})
    assert card.transferability != "direct" and card.applicable_regimes
    assert "source_horizon_observations" in card.unimplementable_fields
    assert (
        annotate_local_v2("Book-to-market predicts stock returns.", {}).transferability
        == "non_transferable"
    )
    assert (
        annotate_local_v2("Share turnover predicts stock returns.", {}).transferability == "direct"
    )
    lookahead = annotate_local_v2(
        "Share turnover predicts stock returns using next-day returns.", {}
    )
    assert lookahead.transferability == "non_transferable"
    assert "future_realizations" in lookahead.unimplementable_fields


def test_v2_redaction_checks_combined_normalized_output():
    card = annotate_local_v2("Past winners continue to outperform in equity markets.", {})
    combined = card.model_copy(
        update={
            "mechanism_summary": "Quiet markets reveal four patterns",
            "failure_modes": ["worth checking before raising exposure"],
        }
    )
    with pytest.raises(UnsafeAnnotation):
        validate_annotation(
            combined,
            source_text=(
                "Ｑｕｉｅｔ markets reveal four pat-\nterns worth checking before raising exposure."
            ),
            strict=True,
        )
    with pytest.raises(UnsafeAnnotation):
        validate_annotation(
            card.model_copy(update={"proxy_hints": ["ｘ", "＝", "ｙ"]}),
            source_text="unrelated",
            strict=True,
        )
