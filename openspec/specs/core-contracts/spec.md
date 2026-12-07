# core-contracts Specification

## Purpose

Defines the zero-heavy-dependency shared schema layer (`bookalpha.schemas`), canonical enumerations, four decoupling data contracts, and typed cross-module interface signatures enabling independent development and offline artifact serialization across M1-M6.

## Requirements

### Requirement: Acyclic zero-heavy-dependency schema layer
The shared schema layer under `src/bookalpha/schemas/` SHALL depend only on the Python standard library and core schema validation primitives, and MUST NOT import domain subpackages (`data`, `rag`, `sandbox`, `diagnostics`, `agents`, `backtest`) or optional third-party libraries.

#### Scenario: Importing schemas without domain or optional deps
- **WHEN** a downstream consumer such as `backend` or a test suite imports `bookalpha.schemas`
- **THEN** the import completes cleanly without loading `numpy`, `pandas`, `pyqlib`, `faiss`, `langgraph`, or `fastapi`, and introduces no circular imports

### Requirement: Canonical field whitelist and shared enumerations
The schema layer SHALL expose immutable definitions for the 13 strictly causal `AVAILABLE_FIELDS` whitelist and canonical string enumerations covering `SplitMode`, `LibraryType`, `FactorFamily`, `Transferability`, all 15 `DecaySymptom` values, `DerivationType`, `CriticDecision`, `RejectReasonCategory`, `AgentDecision`, and `NodeStatus`.

#### Scenario: Auxiliary backtest columns excluded from factor whitelist
- **WHEN** a consumer inspects `AVAILABLE_FIELDS`
- **THEN** it contains the 13 causal fields (`open`, `high`, `low`, `close`, `volume`, `vwap`, `amount`, `turnover`, `market_cap`, `industry`, `is_limit_up`, `is_limit_down`, `is_suspended`) and excludes `is_st` and `t+1` matching flags

#### Scenario: Enum values reject undocumented labels
- **WHEN** a model receives an unrecognized `decay_symptom` or `transferability` string during deserialization
- **THEN** validation fails with a clear enumeration error

### Requirement: Dual-library RAG contract and ReAct tool signatures
The system SHALL define JSON-serializable `ChunkMetadata` and `KnowledgeCard` models explicitly separating abstracted `mechanism_summary` from raw `text` plus three-tier `transferability`, and MUST expose the three ReAct tool signatures (`search_alpha_ideas`, `search_remediation`, `get_chapter_context`) with defaults aligned to the design specification.

#### Scenario: ChunkMetadata JSON round-trip
- **WHEN** a valid `ChunkMetadata` record with `proxyable` transferability, `proxy_hints`, `decay_symptoms`, `mechanism_summary`, and raw `text` is serialized to JSON and parsed back
- **THEN** all fields and enum types are preserved identically

#### Scenario: Default view masks raw formulas
- **WHEN** a caller inspects the signature of `search_alpha_ideas`
- **THEN** `view` defaults to `"mechanism_card"`, `include_proxyable` defaults to `True`, and `top_k` defaults to `5`

### Requirement: Factor function, quant_ops, and sandbox report contracts
The system SHALL define a typed `ComputeFactorFn` callable contract `(df) -> Series`, a JSON-serializable `SandboxReport` capturing AST metrics, dynamic leakage check results, and output health checks, and exact stub signatures for all 28 `quant_ops` operators (18 time-series and 10 cross-sectional).

#### Scenario: SandboxReport captures failure diagnostics
- **WHEN** a `SandboxReport` records a dynamic lookahead mismatch with a first divergent trade date or an AST edit-distance constant-only violation
- **THEN** it validates cleanly and round-trips through JSON without losing diagnostic details

#### Scenario: All documented quant_ops signatures exist
- **WHEN** a caller inspects `bookalpha.sandbox.quant_ops`
- **THEN** all 18 time-series operators (including `ts_beta` and `frac_diff`) and all 10 cross-sectional operators (including `cs_weighted_mean`, `cs_group_weighted_mean`, and `cs_neutralize`) are exported with matching parameter names

### Requirement: Six-dimensional diagnosis report contract
The system SHALL define a JSON-serializable `DiagnosisReport` model capturing `Train`/`Valid` metrics across all six IC decay dimensions, triggered `decay_symptoms`, redundancy and originality metrics (`max_pool_corr`, `max_corr_alpha158`), signal sign flip metadata, composite `fitness_score` breakdown, and `ACCEPT` gate evaluation results.

#### Scenario: DiagnosisReport JSON round-trip
- **WHEN** a complete `DiagnosisReport` including multi-horizon RankIC entries, style residual IC, symptom tags, and gate reasons is serialized to JSON and restored
- **THEN** the restored object equals the original model with strict enum and numeric typing

### Requirement: Decoupled agent hypothesis, evolution tree, and artifact contracts
The system SHALL define JSON-serializable contracts for two-part hypotheses (`source_claim` vs `creative_extension`), two-layer `CriticReview`, `RevisionPlan`, and all persisted run artifacts (`EvolutionNode`, `ExperienceEntry`, `ChapterCoverage`, `EventRecord`, `UsageSummary`, `BacktestSummary`).

#### Scenario: First-principles hypothesis allows empty source_claim
- **WHEN** a `HypothesisSpec` has `derivation_type = "first_principles"` and an empty `source_claim` list
- **THEN** validation succeeds while still requiring `creative_extension`

#### Scenario: EvolutionNode enforces lineage fields for JSONL persistence
- **WHEN** an `EvolutionNode` representing a reverted refinement branch is serialized to a single JSONL line and reloaded
- **THEN** `node_id`, `seed_id`, `parent_id`, `base_node_id`, `reverted_from`, `derivation_type`, `source_claim`, `creative_extension`, `critic_review`, `novelty_metrics`, `sandbox_report`, `diagnosis`, `fitness_score`, and `status` are all preserved
