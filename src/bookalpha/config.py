"""Typed experiment configuration, YAML composition, and snapshot persistence."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    model_validator,
)

__all__ = [
    "BacktestConfig",
    "BaseConfig",
    "ConfigCycleError",
    "EvolutionConfig",
    "ExperimentConfig",
    "LLMConfig",
    "RAGConfig",
    "StrictConfigModel",
    "apply_overrides",
    "deep_merge_dicts",
    "load_backtest_config",
    "load_base_config",
    "load_evolution_config",
    "load_experiment_config",
    "load_llm_config",
    "load_rag_config",
    "load_raw_yaml_with_includes",
    "save_config_snapshot",
]

_EnvVarName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
_Quota = Annotated[float, Field(ge=0.0, le=1.0)]
_LGBMScalar = str | int | float | bool | None


def _parse_iso_date(value: object) -> object:
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            if parsed.isoformat() == value:
                return parsed
        raise ValueError("Expected a date in YYYY-MM-DD format")
    return value


_ConfigDate = Annotated[date, BeforeValidator(_parse_iso_date)]


class StrictConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class PathsConfig(StrictConfigModel):
    data_dir: str
    qlib_dir: str
    raw_books_dir: str
    indexes_dir: str
    runs_dir: str
    reports_dir: str


class UniverseConfig(StrictConfigModel):
    primary: str
    generalization: list[str]
    use_dynamic_constituents: bool


class DateRangeConfig(StrictConfigModel):
    start_date: _ConfigDate
    end_date: _ConfigDate


class SplitsConfig(StrictConfigModel):
    train: DateRangeConfig
    valid: DateRangeConfig
    test: DateRangeConfig

    @model_validator(mode="after")
    def validate_chronology(self) -> SplitsConfig:
        train, valid, test = self.train, self.valid, self.test
        if not (
            train.start_date
            <= train.end_date
            < valid.start_date
            <= valid.end_date
            < test.start_date
            <= test.end_date
        ):
            raise ValueError("Train, valid, and test splits must be chronological and disjoint")
        return self


class LabelsConfig(StrictConfigModel):
    primary_horizon: PositiveInt
    diagnostic_horizons: list[PositiveInt]
    expression_template: str
    enforce_valid_end_mask: bool

    @model_validator(mode="after")
    def validate_primary_horizon(self) -> LabelsConfig:
        if self.primary_horizon not in self.diagnostic_horizons:
            raise ValueError("primary_horizon must be listed in diagnostic_horizons")
        return self


class BaseConfig(StrictConfigModel):
    paths: PathsConfig
    universe: UniverseConfig
    splits: SplitsConfig
    labels: LabelsConfig
    random_seed: int


class EndpointConfig(StrictConfigModel):
    base_url_env: _EnvVarName
    api_key_env: _EnvVarName


class ProviderConfig(EndpointConfig):
    protocol: Literal["openai_compatible", "codex_oauth"]


class ModelEndpointConfig(EndpointConfig):
    model: str
    timeout_seconds: int
    max_retries: int


class ParserAPIConfig(StrictConfigModel):
    mineru_api_key_env: _EnvVarName


ReasoningEffort = Literal["low", "medium", "high", "xhigh", "max", "ultra"]


class RoleConfig(StrictConfigModel):
    model: str
    temperature: float
    max_tokens: int
    timeout_seconds: int
    max_retries: int
    reasoning_effort: ReasoningEffort | None = None


class RolesConfig(StrictConfigModel):
    researcher: RoleConfig
    critic: RoleConfig
    coder: RoleConfig
    diagnostician: RoleConfig
    offline_tagger: RoleConfig


class LLMConfig(StrictConfigModel):
    provider: ProviderConfig
    embedding: ModelEndpointConfig
    rerank: ModelEndpointConfig
    parser_api: ParserAPIConfig
    roles: RolesConfig


class ParserConfig(StrictConfigModel):
    backend: str
    fallback_backend: str


class ChunkingConfig(StrictConfigModel):
    target_min_tokens: int
    target_max_tokens: int
    overlap_tokens: int
    preserve_formulas: bool
    preserve_tables: bool

    @model_validator(mode="after")
    def validate_token_limits(self) -> ChunkingConfig:
        if self.target_min_tokens > self.target_max_tokens:
            raise ValueError("target_min_tokens must be at most target_max_tokens")
        if self.overlap_tokens >= self.target_max_tokens:
            raise ValueError("overlap_tokens must be less than target_max_tokens")
        return self


class LibrariesConfig(StrictConfigModel):
    alpha_idea_raw_dir: str
    remediation_raw_dir: str
    alpha_idea_index_dir: str
    remediation_index_dir: str


class RetrievalConfig(StrictConfigModel):
    formula_list_downweight: float
    rrf_k: int
    rerank_candidates: int
    top_k: PositiveInt
    direct_quota: NonNegativeInt
    proxyable_quota: NonNegativeInt
    default_view: str
    include_proxyable: bool
    filter_non_transferable: bool
    agent_cards_only: bool = False
    allow_critic_source_excerpts: bool = False

    @model_validator(mode="after")
    def validate_quota_sum(self) -> RetrievalConfig:
        if self.agent_cards_only and not 1 <= self.top_k <= self.rerank_candidates <= 64:
            raise ValueError("Cards-only retrieval requires top_k <= rerank_candidates <= 64")
        if self.direct_quota + self.proxyable_quota != self.top_k:
            raise ValueError("direct_quota and proxyable_quota must sum to top_k")
        return self


class RAGConfig(StrictConfigModel):
    parser: ParserConfig
    chunking: ChunkingConfig
    libraries: LibrariesConfig
    retrieval: RetrievalConfig


class ExplorationQuotasConfig(StrictConfigModel):
    single_source: _Quota
    cross_synthesis: _Quota
    first_principles: _Quota

    @model_validator(mode="after")
    def validate_quota_sum(self) -> ExplorationQuotasConfig:
        total = self.single_source + self.cross_synthesis + self.first_principles
        if abs(total - 1.0) > 1e-6:
            raise ValueError("Exploration quotas must sum to 1.0 within 1e-6")
        return self


class FitnessConfig(StrictConfigModel):
    lambda_decay: float
    lambda_to: float
    lambda_cplx: float
    lambda_corr: float
    ast_node_baseline: int
    epsilon: float
    corr_penalty_threshold: float
    resid_icir_weight: float


class GateConfig(StrictConfigModel):
    min_valid_rank_ic: float
    min_valid_rank_icir: float
    min_valid_resid_rank_ic: float
    require_positive_long_excess: bool
    max_pool_corr: float
    require_sign_consistency: bool


class SymptomThresholdsConfig(StrictConfigModel):
    overfit_retention_min: float
    temporal_slope_min: float
    fast_decay_halflife_max: float
    slow_lag_ar1_min: float
    regime_ic_spread_min: float
    high_vol_ic_max: float
    style_resid_retention_min: float
    industry_top1_share_max: float
    cost_sharpe_drop_max: float
    limit_ic_loss_max: float
    outlier_ic_gap_max: float
    long_excess_share_min: float
    monotonicity_spearman_min: float
    high_redundancy_corr: float


class SandboxConfig(StrictConfigModel):
    timeout_seconds: int
    memory_limit_mb: int
    min_coverage: float
    min_cross_sectional_std: float
    dynamic_sample_instruments: int
    dynamic_sample_dates: int
    dynamic_atol: float


class EvolutionConfig(StrictConfigModel):
    ablation_name: str
    use_idea_rag: bool
    use_remediation_rag: bool
    use_6d_diagnosis: bool
    budget: int
    max_iter_per_seed: int
    max_critic_retries: int
    max_coder_retries: int
    exploration_quotas: ExplorationQuotasConfig
    fitness: FitnessConfig
    gate: GateConfig
    symptom_thresholds: SymptomThresholdsConfig
    sandbox: SandboxConfig


class StrategyConfig(StrictConfigModel):
    topk: int
    n_drop: int


class StrategiesConfig(StrictConfigModel):
    csi300: StrategyConfig
    csi500: StrategyConfig


class MatchingConfig(StrictConfigModel):
    execution_price: str
    signal_delay_days: int
    enable_limit_filter: bool
    enable_suspension_filter: bool
    enforce_t_plus_1: bool


class CostsConfig(StrictConfigModel):
    buy_commission: float
    sell_commission: float
    stamp_duty: float
    stamp_duty_sensitivity: float
    slippage: float


class SynthesisConfig(StrictConfigModel):
    rolling_icir_window: int
    rolling_icir_lag: int
    winsorize_mad_n: float
    lgbm_params: dict[str, _LGBMScalar | list[_LGBMScalar]]


class SubperiodConfig(DateRangeConfig):
    name: str

    @model_validator(mode="after")
    def validate_chronology(self) -> SubperiodConfig:
        if self.start_date > self.end_date:
            raise ValueError("Subperiod start_date must be at or before end_date")
        return self


class StatsConfig(StrictConfigModel):
    fdr_alpha: float
    extreme_subperiods: list[SubperiodConfig]


class BacktestConfig(StrictConfigModel):
    strategies: StrategiesConfig
    matching: MatchingConfig
    costs: CostsConfig
    synthesis: SynthesisConfig
    stats: StatsConfig


class ExperimentConfig(StrictConfigModel):
    config_frozen: bool = False
    base: BaseConfig
    llm: LLMConfig
    rag: RAGConfig
    evolution: EvolutionConfig
    backtest: BacktestConfig

    @model_validator(mode="after")
    def validate_rolling_icir_lag(self) -> ExperimentConfig:
        # A signal dated t has a label that uses the open at t + horizon + 1.
        minimum = self.base.labels.primary_horizon + 1
        if self.backtest.synthesis.rolling_icir_lag < minimum:
            raise ValueError(
                f"backtest.synthesis.rolling_icir_lag must be at least "
                f"primary_horizon + 1 ({minimum})"
            )
        return self


class ConfigCycleError(ValueError):
    """An include refers back to a file on the active include path."""


def deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge nested mappings and replace lists and scalars with independent copies."""
    merged = deepcopy(dict(base))
    for key, value in override.items():
        previous = merged.get(key)
        if isinstance(previous, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge_dicts(previous, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _collect_overrides(
    target: dict[str, Any], overrides: Mapping[str, Any], prefix: str = ""
) -> None:
    for key, value in overrides.items():
        path = f"{prefix}{key}"
        parts = key.split(".")
        if any(not part for part in parts):
            raise ValueError(f"Invalid override path {path!r}")

        branch = target
        for index, part in enumerate(parts[:-1], start=1):
            child = branch.setdefault(part, {})
            if not isinstance(child, dict):
                parent_path = prefix + ".".join(parts[:index])
                raise ValueError(f"Conflicting overrides at {parent_path!r}: expected a mapping")
            branch = child

        leaf = parts[-1]
        is_mapping = isinstance(value, Mapping)
        if leaf in branch and isinstance(branch[leaf], dict) != is_mapping:
            raise ValueError(f"Conflicting overrides at {path!r}: mapping and scalar values")
        if is_mapping:
            _collect_overrides(branch.setdefault(leaf, {}), value, f"{path}.")
        elif leaf in branch:
            raise ValueError(f"Conflicting overrides at {path!r}: path specified more than once")
        else:
            branch[leaf] = value


def apply_overrides(data: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Apply dotted and nested overrides, rejecting conflicting paths in the override input."""
    nested: dict[str, Any] = {}
    _collect_overrides(nested, overrides)
    return deep_merge_dicts(data, nested)


def load_raw_yaml_with_includes(path: str | Path) -> dict[str, Any]:
    """Load YAML mappings with relative includes merged in declaration order."""
    stack: list[Path] = []
    resolved: dict[Path, dict[str, Any]] = {}

    def load(current: Path) -> dict[str, Any]:
        current = current.resolve()
        if current in stack:
            cycle = stack[stack.index(current) :] + [current]
            trace = " -> ".join(str(file) for file in cycle)
            raise ConfigCycleError(f"Configuration include cycle: {trace}")
        if current in resolved:
            return resolved[current]

        try:
            document = yaml.safe_load(current.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            if not stack:
                raise
            raise FileNotFoundError(f"{stack[-1]} includes missing file {current}") from error

        if not isinstance(document, dict):
            raise ValueError(f"Configuration file {current} must contain a YAML mapping")
        includes = document.pop("includes", [])
        if not isinstance(includes, list) or not all(isinstance(item, str) for item in includes):
            raise ValueError(f"'includes' in {current} must be a list of strings")

        stack.append(current)
        try:
            merged: dict[str, Any] = {}
            for include in includes:
                merged = deep_merge_dicts(merged, load(current.parent / include))
            resolved[current] = deep_merge_dicts(merged, document)
            return resolved[current]
        finally:
            stack.pop()

    return load(Path(path))


_ConfigModel = TypeVar("_ConfigModel", bound=StrictConfigModel)


def _load_domain(path: str | Path, domain: str, model: type[_ConfigModel]) -> _ConfigModel:
    data = load_raw_yaml_with_includes(path)
    if domain not in data:
        raise ValidationError.from_exception_data(
            model.__name__, [{"type": "missing", "loc": (domain,), "input": data}]
        )
    if len(data) > 1:
        raise ValidationError.from_exception_data(
            model.__name__,
            [
                {"type": "extra_forbidden", "loc": (str(key),), "input": value}
                for key, value in data.items()
                if key != domain
            ],
        )
    return model.model_validate(data[domain])


def load_base_config(path: str | Path) -> BaseConfig:
    return _load_domain(path, "base", BaseConfig)


def load_llm_config(path: str | Path) -> LLMConfig:
    return _load_domain(path, "llm", LLMConfig)


def load_rag_config(path: str | Path) -> RAGConfig:
    return _load_domain(path, "rag", RAGConfig)


def load_evolution_config(path: str | Path) -> EvolutionConfig:
    return _load_domain(path, "evolution", EvolutionConfig)


def load_backtest_config(path: str | Path) -> BacktestConfig:
    return _load_domain(path, "backtest", BacktestConfig)


def load_experiment_config(
    path: str | Path, overrides: Mapping[str, Any] | None = None
) -> ExperimentConfig:
    data = load_raw_yaml_with_includes(path)
    if overrides is not None:
        data = apply_overrides(data, overrides)
    return ExperimentConfig.model_validate(data)


def save_config_snapshot(config: ExperimentConfig, path: str | Path) -> Path:
    """Persist the resolved configuration with environment variable names intact."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    snapshot = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    destination.write_text(snapshot, encoding="utf-8")
    return destination
