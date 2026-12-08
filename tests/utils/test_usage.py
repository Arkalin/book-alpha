"""Usage accounting and persistence tests."""

from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from bookalpha.schemas import RoleUsage, UsageSummary
from bookalpha.utils import usage
from bookalpha.utils.usage import load_usage_summary, record_role_usage, save_usage_summary


def test_record_role_usage_recalculates_totals_across_roles_and_models() -> None:
    summary = UsageSummary(exp_id="run")
    record_role_usage(
        summary,
        role="researcher",
        model="model-a",
        input_tokens=12,
        output_tokens=4,
        retries=2,
        estimated_cost_usd=0.125,
    )
    record_role_usage(
        summary,
        role="critic",
        model="model-b",
        input_tokens=5,
        output_tokens=2,
        retries=1,
        estimated_cost_usd=0.5,
    )
    summary.total_requests = 0  # Rebuild the total even if a checkpoint had a stale value.
    result = record_role_usage(
        summary,
        role="researcher",
        model="model-b",
        input_tokens=8,
        output_tokens=6,
        retries=3,
        estimated_cost_usd=0.25,
    )

    assert result is summary
    assert summary == UsageSummary(
        exp_id="run",
        roles={
            "researcher": RoleUsage(
                role="researcher",
                model="model-b",
                requests=2,
                retries=5,
                input_tokens=20,
                output_tokens=10,
                estimated_cost_usd=0.375,
            ),
            "critic": RoleUsage(
                role="critic",
                model="model-b",
                requests=1,
                retries=1,
                input_tokens=5,
                output_tokens=2,
                estimated_cost_usd=0.5,
            ),
        },
        total_requests=3,
        total_retries=6,
        total_input_tokens=25,
        total_output_tokens=12,
        total_estimated_cost_usd=0.875,
    )


@pytest.mark.parametrize(
    ("role", "model", "field"),
    [("", "model", "role"), (None, "model", "role"), ("coder", "", "model"), ("coder", 1, "model")],
)
def test_record_role_usage_rejects_invalid_names(role: object, model: object, field: str) -> None:
    summary = UsageSummary(exp_id="run")

    with pytest.raises(ValueError, match=field):
        record_role_usage(
            summary, role=cast(str, role), model=cast(str, model), input_tokens=0, output_tokens=0
        )

    assert summary == UsageSummary(exp_id="run")


@pytest.mark.parametrize(
    ("input_tokens", "output_tokens", "retries", "cost", "field"),
    [
        (-1, 0, 0, 0.0, "input_tokens"),
        (0, -1, 0, 0.0, "output_tokens"),
        (0, 0, -1, 0.0, "retries"),
        (True, 0, 0, 0.0, "input_tokens"),
        (0, False, 0, 0.0, "output_tokens"),
        (0, 0, True, 0.0, "retries"),
        (0, 0, 0, False, "estimated_cost_usd"),
        (0, 0, 0, "0.25", "estimated_cost_usd"),
        pytest.param(0, 0, 0, 10**400, "estimated_cost_usd", id="cost-exceeds-float-range"),
        (0, 0, 0, -0.25, "estimated_cost_usd"),
        (0, 0, 0, float("nan"), "estimated_cost_usd"),
        (0, 0, 0, float("inf"), "estimated_cost_usd"),
        (0, 0, 0, float("-inf"), "estimated_cost_usd"),
    ],
)
def test_record_role_usage_rejects_invalid_values(
    input_tokens: int, output_tokens: int, retries: int, cost: object, field: str
) -> None:
    summary = UsageSummary(exp_id="run")

    with pytest.raises(ValueError, match=field):
        record_role_usage(
            summary,
            role="coder",
            model="model-a",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            retries=retries,
            estimated_cost_usd=cast(float, cost),
        )

    assert summary == UsageSummary(exp_id="run")


@pytest.mark.parametrize("role", ["researcher", "critic"])
def test_record_role_usage_rejects_cost_overflow_without_mutation(role: str) -> None:
    summary = UsageSummary(exp_id="run")
    record_role_usage(
        summary,
        role="researcher",
        model="model-a",
        input_tokens=12,
        output_tokens=4,
        estimated_cost_usd=1e308,
    )
    original = summary.model_copy(deep=True)

    with pytest.raises(ValueError, match="estimated_cost_usd"):
        record_role_usage(
            summary,
            role=role,
            model="model-b",
            input_tokens=5,
            output_tokens=2,
            retries=1,
            estimated_cost_usd=1e308,
        )

    assert summary == original


def test_usage_summary_round_trips_and_overwrites_with_zero_default_cost(tmp_path: Path) -> None:
    path = tmp_path / "run" / "usage.json"
    summary = UsageSummary(exp_id="实验")
    assert save_usage_summary(summary, path) == path
    assert load_usage_summary(str(path)) == summary

    record_role_usage(summary, role="coder", model="gpt-4o", input_tokens=100, output_tokens=50)
    assert summary.roles["coder"].estimated_cost_usd == 0.0
    assert summary.total_estimated_cost_usd == 0.0
    assert save_usage_summary(summary, str(path)) == path

    expected_json = summary.model_dump_json(indent=2) + "\n"
    assert path.read_bytes() == expected_json.encode("utf-8")
    assert UsageSummary.model_validate_json(path.read_bytes()) == summary
    assert load_usage_summary(path) == summary
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize(
    ("field", "value"),
    [("total_requests", -1), ("total_estimated_cost_usd", float("inf"))],
)
def test_invalid_usage_summary_preserves_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: int | float
) -> None:
    path = tmp_path / "usage.json"
    original = UsageSummary(exp_id="run")
    save_usage_summary(original, path)
    original_payload = path.read_bytes()
    invalid = original.model_copy(update={field: value})

    def fail_open(*args: object, **kwargs: object) -> None:
        pytest.fail("invalid summary must be rejected before opening a temporary file")

    monkeypatch.setattr(usage, "NamedTemporaryFile", fail_open)
    with pytest.raises(ValidationError, match=field):
        save_usage_summary(invalid, path)

    assert path.read_bytes() == original_payload
    assert load_usage_summary(path) == original
    assert list(tmp_path.iterdir()) == [path]


def test_failed_usage_summary_replace_preserves_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "usage.json"
    original = UsageSummary(exp_id="original")
    updated = UsageSummary(exp_id="updated")
    save_usage_summary(original, path)

    def fail_replace(source: str, destination: Path) -> None:
        staged = Path(source)
        assert destination == path
        assert staged != path
        assert staged.parent == path.parent
        assert load_usage_summary(staged) == updated
        assert load_usage_summary(destination) == original
        raise OSError("replace failed")

    monkeypatch.setattr(usage.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        save_usage_summary(updated, path)

    assert load_usage_summary(path) == original
    assert list(tmp_path.iterdir()) == [path]


def test_load_usage_summary_rejects_invalid_schema(tmp_path: Path) -> None:
    path = tmp_path / "usage.json"
    path.write_text('{"roles": {}}', encoding="utf-8")

    with pytest.raises(ValidationError, match="exp_id"):
        load_usage_summary(path)
