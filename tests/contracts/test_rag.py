"""M2 public ReAct arguments and return models."""

from inspect import signature
from typing import get_type_hints

import pytest

from bookalpha.schemas import ChapterContext, RetrievalResult


@pytest.mark.parametrize(
    ("name", "parameter_names", "defaults"),
    [
        (
            "search_alpha_ideas",
            ("query", "factor_family", "exclude_chapters", "view", "include_proxyable", "top_k"),
            {
                "factor_family": None,
                "exclude_chapters": None,
                "view": "mechanism_card",
                "include_proxyable": True,
                "top_k": 5,
            },
        ),
        ("search_remediation", ("symptoms", "query", "top_k"), {"top_k": 5}),
        (
            "get_chapter_context",
            ("chunk_id", "window", "include_raw_formula"),
            {"window": 1, "include_raw_formula": True},
        ),
    ],
)
def test_rag_tool_signature(
    name: str, parameter_names: tuple[str, ...], defaults: dict[str, object]
) -> None:
    from bookalpha.rag import tools

    tool = getattr(tools, name)
    parameters = signature(tool).parameters
    assert tuple(parameters) == parameter_names
    for key, expected in defaults.items():
        actual = parameters[key].default
        assert type(actual) is type(expected)
        assert actual == expected
    expected_type = ChapterContext if name == "get_chapter_context" else list[RetrievalResult]
    assert get_type_hints(tool)["return"] == expected_type
