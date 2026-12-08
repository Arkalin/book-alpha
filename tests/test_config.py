from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from bookalpha.config import (
    BacktestConfig,
    BaseConfig,
    ConfigCycleError,
    EvolutionConfig,
    LLMConfig,
    RAGConfig,
    StrictConfigModel,
    apply_overrides,
    deep_merge_dicts,
    load_backtest_config,
    load_base_config,
    load_evolution_config,
    load_experiment_config,
    load_llm_config,
    load_rag_config,
    load_raw_yaml_with_includes,
    save_config_snapshot,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
FULL_CONFIG = CONFIG_DIR / "ablations" / "full.yaml"
DOMAIN_NAMES = ("base", "llm", "rag", "evolution", "backtest")
DRAFT_MARKER = "# DRAFT: freeze before formal ablation"


@pytest.mark.parametrize(
    ("domain", "loader", "model"),
    [
        ("base", load_base_config, BaseConfig),
        ("llm", load_llm_config, LLMConfig),
        ("rag", load_rag_config, RAGConfig),
        ("evolution", load_evolution_config, EvolutionConfig),
        ("backtest", load_backtest_config, BacktestConfig),
    ],
)
def test_standalone_domain_loads(
    domain: str,
    loader: Callable[[Path], StrictConfigModel],
    model: type[StrictConfigModel],
) -> None:
    path = CONFIG_DIR / f"{domain}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw.keys() == {domain}

    config = loader(path)
    assert isinstance(config, model)
    assert config.model_dump(mode="json") == raw[domain]


def test_base_dates_and_label_definition() -> None:
    config = load_base_config(CONFIG_DIR / "base.yaml")
    assert config.splits.train.start_date == date(2016, 1, 1)
    assert config.splits.train.end_date == date(2020, 12, 31)
    assert config.splits.valid.start_date == date(2021, 1, 1)
    assert config.splits.valid.end_date == date(2023, 12, 31)
    assert config.splits.test.start_date == date(2024, 1, 1)
    assert config.splits.test.end_date == date(2025, 12, 31)
    assert config.labels.primary_horizon == 5
    assert config.labels.diagnostic_horizons == [1, 2, 3, 5, 10, 20]
    assert config.labels.expression_template == "Ref($open, -{h_plus_1})/Ref($open, -1) - 1"
    assert config.labels.enforce_valid_end_mask


def test_codex_overlay_is_explicit_and_round_trips(tmp_path: Path) -> None:
    legacy = load_experiment_config(FULL_CONFIG)
    selected = load_experiment_config(CONFIG_DIR / "codex-oauth.yaml")
    assert legacy.llm.provider.protocol == "openai_compatible"
    assert legacy.llm.roles.researcher.model == "gpt-4.1"
    assert selected.llm.provider.protocol == "codex_oauth"
    assert selected.llm.roles.researcher.model == "gpt-6.2-sol"
    assert selected.llm.embedding == legacy.llm.embedding
    assert selected.llm.rerank == legacy.llm.rerank
    assert selected.llm.roles.offline_tagger == legacy.llm.roles.offline_tagger

    snapshot = save_config_snapshot(selected, tmp_path / "config_snapshot.yaml")
    assert load_experiment_config(snapshot) == selected
    with pytest.raises(ValidationError, match="protocol"):
        load_experiment_config(FULL_CONFIG, {"llm.provider.protocol": "codex-oauth"})


def test_astra_xhigh_overlay_uses_explicit_effort_for_online_roles(tmp_path: Path) -> None:
    path = CONFIG_DIR / "codex-oauth-astra-xhigh.yaml"
    original = load_experiment_config(CONFIG_DIR / "codex-oauth.yaml")
    cfg = load_experiment_config(path)
    for name in ("researcher", "diagnostician", "critic", "coder"):
        role = getattr(cfg.llm.roles, name)
        assert (role.model, role.reasoning_effort, role.timeout_seconds) == (
            "gpt-6.2-astra",
            "xhigh",
            900,
        )
        assert getattr(original.llm.roles, name).reasoning_effort is None
    assert cfg.llm.roles.offline_tagger == original.llm.roles.offline_tagger
    assert cfg.rag.retrieval.agent_cards_only
    assert load_experiment_config(save_config_snapshot(cfg, tmp_path / "config.yaml")) == cfg
    with pytest.raises(ValidationError, match="reasoning_effort"):
        load_experiment_config(path, {"llm.roles.critic.reasoning_effort": "extra-high"})


@pytest.mark.parametrize(
    ("domain", "draft_keys"),
    [
        ("base", {"random_seed"}),
        ("llm", {"model", "temperature", "max_tokens", "timeout_seconds", "max_retries"}),
        (
            "rag",
            {
                "formula_list_downweight",
                "rrf_k",
                "rerank_candidates",
                "top_k",
                "direct_quota",
                "proxyable_quota",
            },
        ),
        (
            "evolution",
            {"single_source", "lambda_decay", "overfit_retention_min", "memory_limit_mb"},
        ),
        ("backtest", {"lgbm_params", "fdr_alpha", "extreme_subperiods"}),
    ],
)
def test_provisional_defaults_have_draft_comments(domain: str, draft_keys: set[str]) -> None:
    source = (CONFIG_DIR / f"{domain}.yaml").read_text(encoding="utf-8")
    marked_keys = {
        line.strip().split(":", 1)[0] for line in source.splitlines() if DRAFT_MARKER in line
    }
    assert draft_keys <= marked_keys


@pytest.mark.parametrize(
    ("name", "idea", "remediation", "diagnosis", "iterations"),
    [
        ("no_rag", False, False, True, 4),
        ("no_evolution", True, False, False, 1),
        ("no_diagnosis", True, False, False, 4),
        ("full", True, True, True, 4),
    ],
)
def test_ablations_match_matrix_and_override_only_five_keys(
    name: str, idea: bool, remediation: bool, diagnosis: bool, iterations: int
) -> None:
    path = CONFIG_DIR / "ablations" / f"{name}.yaml"
    expected = {
        "ablation_name": name,
        "use_idea_rag": idea,
        "use_remediation_rag": remediation,
        "use_6d_diagnosis": diagnosis,
        "max_iter_per_seed": iterations,
    }
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert list(raw) == ["includes", "evolution"]
    assert raw["includes"] == [f"../{domain}.yaml" for domain in DOMAIN_NAMES]
    assert raw["evolution"] == expected

    config = load_experiment_config(path)
    assert config.evolution.model_dump(include=set(expected)) == expected
    assert config.evolution.budget == load_evolution_config(CONFIG_DIR / "evolution.yaml").budget
    assert config.evolution.budget == 50
    assert config.base == load_base_config(CONFIG_DIR / "base.yaml")
    assert config.llm == load_llm_config(CONFIG_DIR / "llm.yaml")
    assert config.rag == load_rag_config(CONFIG_DIR / "rag.yaml")
    assert config.backtest == load_backtest_config(CONFIG_DIR / "backtest.yaml")


def test_recursive_merge_preserves_evolution_siblings(tmp_path: Path) -> None:
    path = tmp_path / "experiment.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "includes": [str(FULL_CONFIG)],
                "evolution": {"fitness": {"lambda_decay": 0.5}},
            }
        ),
        encoding="utf-8",
    )
    config = load_experiment_config(path)
    original = load_experiment_config(FULL_CONFIG)
    assert config.evolution.fitness.lambda_decay == 0.5
    assert config.evolution.fitness.lambda_to == original.evolution.fitness.lambda_to
    assert config.evolution.exploration_quotas == original.evolution.exploration_quotas
    assert config.evolution.sandbox == original.evolution.sandbox


def test_deep_merge_replaces_lists_and_scalars_without_mutating_inputs() -> None:
    base = {"section": {"keep": [1], "items": [2, 3], "value": 4}}
    override = {"section": {"items": [5], "value": {"nested": 6}}}
    merged = deep_merge_dicts(base, override)
    assert merged == {"section": {"keep": [1], "items": [5], "value": {"nested": 6}}}

    merged["section"]["keep"].append(7)
    merged["section"]["items"].append(8)
    merged["section"]["value"]["nested"] = 9
    assert base == {"section": {"keep": [1], "items": [2, 3], "value": 4}}
    assert override == {"section": {"items": [5], "value": {"nested": 6}}}


def test_missing_include_names_parent_and_missing_file(tmp_path: Path) -> None:
    parent = tmp_path / "parent.yaml"
    parent.write_text("includes: [missing.yaml]\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError) as error:
        load_raw_yaml_with_includes(parent)

    assert str(parent.resolve()) in str(error.value)
    assert str((tmp_path / "missing.yaml").resolve()) in str(error.value)


@pytest.mark.parametrize("includes", ["null", "base.yaml", "[1]", "{path: base.yaml}"])
def test_includes_must_be_a_list_of_strings(tmp_path: Path, includes: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(f"includes: {includes}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list of strings"):
        load_raw_yaml_with_includes(path)


@pytest.mark.parametrize("mutual", [False, True], ids=["self-cycle", "mutual-cycle"])
def test_include_cycles_report_a_trace(tmp_path: Path, mutual: bool) -> None:
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    if mutual:
        a.write_text("includes: [b.yaml]\n", encoding="utf-8")
        b.write_text("includes: [./a.yaml]\n", encoding="utf-8")
        expected = [a, b, a]
    else:
        a.write_text("includes: [./a.yaml]\n", encoding="utf-8")
        expected = [a, a]

    with pytest.raises(ConfigCycleError) as error:
        load_raw_yaml_with_includes(a)

    assert isinstance(error.value, ValueError)
    assert " -> ".join(str(path.resolve()) for path in expected) in str(error.value)


def test_diamond_includes_apply_each_branch_in_order(tmp_path: Path) -> None:
    (tmp_path / "shared.yaml").write_text("value: shared\n", encoding="utf-8")
    (tmp_path / "left.yaml").write_text(
        "includes: [shared.yaml]\nvalue: left\nleft: true\n", encoding="utf-8"
    )
    (tmp_path / "right.yaml").write_text(
        "includes: [./shared.yaml]\nright: true\n", encoding="utf-8"
    )
    top = tmp_path / "top.yaml"
    top.write_text("includes: [left.yaml, right.yaml]\n", encoding="utf-8")

    assert load_raw_yaml_with_includes(top) == {"value": "shared", "left": True, "right": True}


def test_dotted_and_nested_overrides_leave_yaml_unchanged() -> None:
    source_paths = [FULL_CONFIG, CONFIG_DIR / "evolution.yaml"]
    original_bytes = [path.read_bytes() for path in source_paths]
    dotted = load_experiment_config(FULL_CONFIG, {"evolution.budget": 9})
    nested = load_experiment_config(FULL_CONFIG, {"evolution": {"fitness": {"lambda_decay": 0.5}}})
    assert dotted.evolution.budget == 9
    assert nested.evolution.fitness.lambda_decay == 0.5
    assert nested.evolution.budget == 50
    assert [path.read_bytes() for path in source_paths] == original_bytes


def test_mixed_override_paths_preserve_siblings() -> None:
    original = {"evolution": {"budget": 50, "fitness": {"lambda_to": 0.2}}}
    overrides = {"evolution.budget": 9, "evolution": {"fitness": {"lambda_decay": 0.5}}}
    assert apply_overrides(original, overrides) == {
        "evolution": {"budget": 9, "fitness": {"lambda_decay": 0.5, "lambda_to": 0.2}}
    }
    assert original["evolution"]["budget"] == 50


@pytest.mark.parametrize(
    "overrides",
    [
        {"evolution": 1, "evolution.budget": 9},
        {"evolution.budget": 9, "evolution": 1},
        {"evolution": {"fitness": 1}, "evolution.fitness.lambda_decay": 0.5},
    ],
)
def test_conflicting_override_paths_raise_value_error(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Conflicting overrides at 'evolution"):
        apply_overrides({}, overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"evolution.budget": 9, "evolution": {"budget": 50}},
        {"evolution": {"budget": 50}, "evolution.budget": 9},
    ],
)
def test_duplicate_normalized_override_path_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"'evolution\.budget': path specified more than once"):
        load_experiment_config(FULL_CONFIG, overrides)


@pytest.mark.parametrize(
    ("document", "error_type"),
    [
        ({"unexpected": {}}, "missing"),
        ({"base": {}, "unexpected": {}}, "extra_forbidden"),
    ],
)
def test_standalone_loaders_require_exact_domain_key(
    tmp_path: Path, document: dict[str, Any], error_type: str
) -> None:
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValidationError) as error:
        load_base_config(path)
    assert error.value.errors()[0]["type"] == error_type


def test_unknown_yaml_key_is_forbidden(tmp_path: Path) -> None:
    path = tmp_path / "experiment.yaml"
    path.write_text(
        yaml.safe_dump({"includes": [str(FULL_CONFIG)], "evolution": {"budegt": 9}}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="Extra inputs are not permitted") as error:
        load_experiment_config(path)
    assert error.value.errors()[0]["loc"] == ("evolution", "budegt")


def test_unknown_override_key_is_forbidden() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted") as error:
        load_experiment_config(FULL_CONFIG, {"evolution.budegt": 9})
    assert error.value.errors()[0]["loc"] == ("evolution", "budegt")


@pytest.mark.parametrize(
    ("key", "value", "error_type"),
    [
        ("evolution.budget", True, "int_type"),
        ("evolution.budget", "9", "int_type"),
        ("config_frozen", 1, "bool_type"),
        ("evolution.use_idea_rag", "false", "bool_type"),
        ("evolution.fitness.lambda_to", "0.2", "float_type"),
        ("base.splits.train.start_date", 0, "date_type"),
    ],
)
def test_config_does_not_coerce_invalid_types(key: str, value: object, error_type: str) -> None:
    with pytest.raises(ValidationError) as error:
        load_experiment_config(FULL_CONFIG, {key: value})

    [detail] = error.value.errors()
    assert detail["loc"] == tuple(key.split("."))
    assert detail["type"] == error_type


@pytest.mark.parametrize("start_date", ["2016-02-01", date(2016, 2, 1)])
def test_strict_config_accepts_iso_date_strings_and_native_dates(start_date: str | date) -> None:
    config = load_experiment_config(FULL_CONFIG, {"base.splits.train.start_date": start_date})
    assert config.base.splits.train.start_date == date(2016, 2, 1)


@pytest.mark.parametrize("lag", [None, 10, 11, 12])
def test_rolling_icir_lag_accounts_for_label_availability(lag: int | None) -> None:
    overrides = {"base.labels.primary_horizon": 10}
    if lag is not None:
        overrides["backtest.synthesis.rolling_icir_lag"] = lag

    if lag is None or lag < 11:
        with pytest.raises(ValidationError, match=r"rolling_icir_lag must be at least .*\(11\)"):
            load_experiment_config(FULL_CONFIG, overrides)
    else:
        config = load_experiment_config(FULL_CONFIG, overrides)
        assert config.backtest.synthesis.rolling_icir_lag == lag


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"base.splits.valid.start_date": "2020-12-31"}, "chronological and disjoint"),
        ({"base.splits.test.start_date": "2023-12-31"}, "chronological and disjoint"),
        (
            {
                "base.splits.train.start_date": "2020-12-30",
                "base.splits.train.end_date": "2016-01-01",
            },
            "chronological and disjoint",
        ),
        ({"evolution.exploration_quotas.single_source": 0.1}, "must sum to 1.0"),
        ({"evolution.exploration_quotas.single_source": -0.1}, "greater than or equal to 0"),
        ({"evolution.exploration_quotas.single_source": 1.1}, "less than or equal to 1"),
        ({"rag.retrieval.direct_quota": 4}, "must sum to top_k"),
        ({"rag.retrieval.direct_quota": -1}, "greater than or equal to 0"),
        ({"rag.retrieval.proxyable_quota": -1}, "greater than or equal to 0"),
        ({"rag.retrieval.top_k": 0}, "greater than 0"),
        ({"base.labels.primary_horizon": 4}, "must be listed in diagnostic_horizons"),
        ({"rag.chunking.target_min_tokens": 1001}, "must be at most target_max_tokens"),
        ({"rag.chunking.overlap_tokens": 1000}, "must be less than target_max_tokens"),
        (
            {
                "backtest.stats.extreme_subperiods": [
                    {"name": "invalid", "start_date": "2024-02-01", "end_date": "2024-01-31"}
                ]
            },
            "Subperiod start_date must be at or before end_date",
        ),
        ({"evolution.budget": "nine"}, "valid integer"),
        ({"llm.provider.api_key_env": "sk-plaintext-key"}, "match pattern"),
    ],
)
def test_invalid_configuration_is_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        load_experiment_config(FULL_CONFIG, overrides)


def test_snapshot_round_trip_preserves_env_names_without_secret_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets = {
        "LLM_API_KEY": "sk-super-secret-mock-value-12345",
        "EMBED_API_KEY": "sk-embedding-mock-value",
        "RERANK_API_KEY": "sk-rerank-mock-value",
        "MINERU_API_KEY": "sk-mineru-mock-value",
        "LLM_BASE_URL": "https://llm.example.invalid/v1",
        "EMBED_BASE_URL": "https://embed.example.invalid/v1",
        "RERANK_BASE_URL": "https://rerank.example.invalid/v1",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)

    config = load_experiment_config(FULL_CONFIG)
    assert config.config_frozen is False
    path = tmp_path / "run" / "config_snapshot.yaml"
    assert save_config_snapshot(config, path) == path

    snapshot = path.read_text(encoding="utf-8")
    for name, value in secrets.items():
        assert name in snapshot
        assert value not in snapshot
    assert "includes" not in yaml.safe_load(snapshot)
    assert load_experiment_config(path) == config
