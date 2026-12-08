# Spec Delta

## ADDED Requirements

### Requirement: Explicit Codex experiment configuration
Codex OAuth SHALL be an explicit opt-in in experiment configuration. Resolved snapshots MUST retain the selected provider and the role model names but contain no OAuth credentials. Existing configurations and snapshots SHALL continue to use the existing authentication and model routing without migration.

#### Scenario: Switch only the selected local experiment
- **WHEN** the operator runs with a configuration selecting Codex OAuth and supported Codex role models
- **THEN** the selection and role model names appear in its resolved snapshot, but no credential values or authorization responses appear there
- **AND** other invocations using the default configuration continue to use the existing OpenAI-compatible provider

#### Scenario: Codex selection does not reconfigure independent services
- **WHEN** an experiment is run with Codex OAuth
- **THEN** Embedding and Rerank continue using their own configured API credentials
- **AND** standalone offline corpus tagging and PDF parsing keep their independent configurations
