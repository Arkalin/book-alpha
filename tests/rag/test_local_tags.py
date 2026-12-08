import pytest

from bookalpha.rag.local_tags import NoMechanism, annotate_local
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
