# experiment-config Specification

## Purpose

Defines the domain-split YAML configuration files, ablation inheritance and recursive override resolution, strict schema validation, and secret-free configuration snapshot persistence required for reproducible equal-budget BookAlpha experiments.

## Requirements

### Requirement: Self-contained domain YAML configurations
The repository SHALL provide five standalone YAML files under `configs/` (`base.yaml`, `llm.yaml`, `rag.yaml`, `evolution.yaml`, `backtest.yaml`) so single-domain scripts can load their own configuration independently, and provisional defaults not yet frozen before formal ablations MUST carry explicit `# DRAFT` comments.

#### Scenario: Loading a standalone domain config
- **WHEN** a caller loads `configs/base.yaml` or `configs/rag.yaml` individually
- **THEN** the loader returns a valid typed configuration object for that domain with all required fields populated

#### Scenario: Provisional hyperparameter defaults are marked
- **WHEN** a reviewer inspects unfinalized numeric defaults such as fitness penalty weights, formula-list downweight factor, or symptom thresholds
- **THEN** those YAML entries are populated with valid initial numbers accompanied by `# DRAFT` comments

### Requirement: Ablation configuration inheritance via includes
The repository SHALL provide four ablation files under `configs/ablations/` (`no_rag.yaml`, `no_evolution.yaml`, `no_diagnosis.yaml`, `full.yaml`) that compose the five domain files via relative `includes:` lists and specify only ablation-specific overrides.

#### Scenario: Resolving ablation flags from matrix
- **WHEN** a caller loads each of the four files under `configs/ablations/`
- **THEN** all four share identical date splits, label definitions, fees, and default budget while overriding `use_idea_rag`, `use_remediation_rag`, `use_6d_diagnosis`, and `max_iter_per_seed` according to the design matrix

#### Scenario: Recursive merge preserves sibling keys
- **WHEN** an ablation file overrides a single nested key inside `evolution`
- **THEN** sibling keys under `evolution` inherited from `configs/evolution.yaml` remain intact rather than being replaced

#### Scenario: Missing included file raises explicit error
- **WHEN** a YAML file lists a non-existent relative path under `includes:`
- **THEN** the configuration loader fails immediately with a descriptive file-not-found error

#### Scenario: Cyclic includes are rejected
- **WHEN** configuration files reference each other in an `includes:` cycle
- **THEN** the configuration loader rejects the cycle with an explicit error instead of recursing infinitely

### Requirement: CLI override application and strict validation
The configuration loader SHALL accept explicit override values from CLI arguments applied after file merging, and MUST reject unknown keys, invalid types, or violated domain invariants (such as non-chronological `Train`/`Valid`/`Test` splits or exploration quotas not summing to `1.0`).

#### Scenario: CLI override supersedes YAML value
- **WHEN** a caller loads `configs/ablations/full.yaml` with an override setting `evolution.budget` to `9`
- **THEN** the validated configuration sets `evolution.budget == 9` while leaving the source YAML unchanged

#### Scenario: Unknown configuration key rejected
- **WHEN** a YAML file or override contains an unrecognized key due to a typo
- **THEN** validation fails with an error identifying the forbidden extra field

#### Scenario: Invalid date split ordering rejected
- **WHEN** `valid.start_date` is earlier than or equal to `train.end_date`, or `test.start_date` is earlier than or equal to `valid.end_date`
- **THEN** configuration validation fails to prevent temporal leakage

#### Scenario: Invalid exploration quota sum rejected
- **WHEN** the configured single-source, cross-synthesis, and first-principles exploration quotas do not sum to `1.0` within floating-point tolerance
- **THEN** configuration validation fails with a descriptive error

### Requirement: Secret-free LLM config and snapshot export
The LLM configuration file SHALL store environment variable names rather than plaintext API keys or credentials, and exporting a resolved experiment configuration to `runs/<exp_id>/config_snapshot.yaml` MUST preserve full reproducibility without writing secret values to disk.

#### Scenario: Snapshot contains env variable references only
- **WHEN** a resolved experiment configuration is exported to `config_snapshot.yaml` while `LLM_API_KEY` is set in the process environment
- **THEN** the written YAML contains the configured variable name (e.g., `LLM_API_KEY`) and MUST NOT contain the live secret value

#### Scenario: Snapshot round-trips cleanly
- **WHEN** an exported `config_snapshot.yaml` is loaded back through the experiment configuration loader
- **THEN** the reloaded typed configuration equals the original resolved configuration
