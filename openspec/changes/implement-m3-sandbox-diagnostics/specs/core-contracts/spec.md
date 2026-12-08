## ADDED Requirements

### Requirement: Structured diagnostic measurement evidence

`DiagnosisReport` SHALL expose optional `DiagnosticEvidence` recording whether Train/Valid primary ICIR, residual IC, five-quantile results and complete sandbox evidence are available. Availability MUST be independent of measured numeric values and human-readable notes. The schema SHALL accept older reports without this field, treating their evidence as unknown rather than confirmed.

#### Scenario: A required measurement is unavailable
- **WHEN** the residual IC cannot be estimated
- **THEN** its evidence flag is false even if its required numeric field uses zero as a placeholder
- **AND** downstream consumers can distinguish it from a measured zero after JSON round-trip

#### Scenario: An older diagnosis is loaded
- **WHEN** a stored diagnosis has no evidence field
- **THEN** deserialization succeeds with unknown evidence
- **AND** reevaluating acceptance cannot infer measurement availability from numeric placeholders or display text
