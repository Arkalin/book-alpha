## Purpose
Run reproducible equal-budget ablations and turn persisted experiment evidence into traceable comparison tables, charts and presentation materials.

## ADDED Requirements

### Requirement: Equal-budget orchestration
The runner SHALL preflight four canonical configs with one positive Valid budget, common market settings and stable group IDs, then delegate to M4. Resume SHALL verify persisted identity, budget and configuration and skip completed groups only if the full budget was used.

#### Scenario: Interrupted matrix
- **WHEN** a matching matrix contains completed, interrupted and absent groups
- **THEN** the runner skips, resumes and starts those groups respectively, and propagates producer failures.

#### Scenario: Frozen evaluation
- **WHEN** the user requests cross-pool evaluation after freezing a complete matrix
- **THEN** the workflow explicitly delegates CSI300 and CSI500 to M1 and surfaces its exit status.

### Requirement: Evidence-based report
The exporter SHALL separate mock and empirical runs, load typed v1 artifacts and retain run, universe, synthesis and split identity. It SHALL report budget usage, acceptance, disposition, costs, originality, robustness and extreme periods with missing measurements identified.

#### Scenario: Synthetic preview
- **WHEN** a mock run has three candidates, two evaluations, one acceptance and no Test
- **THEN** only preview includes it, with acceptance 1/2, distinct derivation counts and unavailable Test metrics.

#### Scenario: Report handoff
- **WHEN** valid runs are exported
- **THEN** Markdown and LaTeX tables, case narratives and presentation source identify the data scope, and requested figures derive from persisted observations.
