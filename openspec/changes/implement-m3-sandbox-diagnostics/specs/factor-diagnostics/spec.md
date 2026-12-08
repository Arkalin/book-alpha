# Spec Delta

## Purpose

为因子进化提供真实计算、可重复且可序列化的六维诊断，区分衰减、状态敏感性、风格暴露和交易摩擦，并通过显式症状、冗余统计、评分和门控向下游提供可执行反馈。

## ADDED Requirements

### Requirement: Evolution-only aligned evaluation

The evaluator SHALL require aligned numeric signals, labels and comparison factors on unique ascending panel indices, with sufficient Train and Valid observations. It MUST reject Test mode, Test-containing panels, unsupported split modes, missing required horizons and failed sandbox results. It MUST mask each horizon's boundary labels independently before computing metrics.

#### Scenario: Test data is passed to evolution
- **WHEN** mode is Test or the input panel contains configured Test dates
- **THEN** evaluation raises an explicit isolation error before computing any metric

#### Scenario: Boundary labels are nonempty but unsafe
- **WHEN** a supplied horizon label remains populated within the final `h+1` exchange sessions of a split
- **THEN** those labels are excluded even if their values were supplied by the caller

#### Scenario: Invalid upstream result
- **WHEN** a comparison signal is misaligned, a configured horizon is absent, or the sandbox report records failure
- **THEN** evaluation rejects the request with a descriptive validation error

### Requirement: Deterministic IC and temporal comparison

The evaluator SHALL calculate daily cross-sectional Pearson IC and Spearman RankIC using finite paired observations, then aggregate by split and year. RankICIR SHALL use daily RankIC mean divided by its sample standard deviation without annualization. It SHALL report rolling temporal slopes, split retention ratios and sign consistency, preserving unavailable optional values as null.

#### Scenario: Known positive cross-sectional ordering
- **WHEN** a date's factor ordering equals its future-return ordering with at least three finite pairs
- **THEN** its RankIC is 1 regardless of a monotone rescaling of the factor

#### Scenario: Too few pairs or constant values
- **WHEN** a date has fewer than three finite pairs or a constant factor or label
- **THEN** its correlation is excluded from temporal aggregation rather than converted to perfect performance
- **AND** insufficient primary data prevents a successful acceptance decision

### Requirement: Signal orientation uses both splits

The evaluator SHALL flip the signal only when both Train and Valid primary RankIC are negative and meet the documented magnitude criterion; it SHALL recompute direction-sensitive metrics after a flip and record the sign metadata. It MUST NOT flip solely to improve Valid or suppress a Train/Valid sign disagreement.

#### Scenario: Both splits support a negative signal
- **WHEN** both split RankIC values are negative and their magnitudes reach the configured minimum RankIC
- **THEN** the signal is oriented negatively and sign metadata records the transformation

#### Scenario: Validation sign disagrees with training
- **WHEN** Train RankIC is positive and Valid RankIC is negative
- **THEN** no validation-only sign flip occurs, the disagreement is reported and the configured consistency gate fails

### Requirement: Horizon and market-state diagnosis

Reports SHALL include configured horizon RankIC/ICIR, lag-one signal autocorrelation and estimable half-life, plus trend, volatility and volume-state conditional metrics. State construction MUST use only historical feature data; absent an explicit benchmark contract, any panel-derived market proxy MUST be identified as a proxy in the report summary.

#### Scenario: Incomplete horizon or state observations
- **WHEN** a horizon or state lacks sufficient finite observations
- **THEN** its unavailable optional result is null or its map entry is omitted, and the limitation is recorded

#### Scenario: Future data cannot redefine past states
- **WHEN** later market data or all Valid labels are changed
- **THEN** previously assigned historical market states and unoriented Train metrics do not change

### Requirement: Industry and style attribution

The evaluator SHALL compare raw RankIC with residual RankIC after date-local industry, log-market-cap, volatility, turnover and momentum exposure removal. It SHALL report style correlations and industry contributions using only finite contemporaneous inputs and causal trailing exposures.

#### Scenario: Pure size exposure is removed
- **WHEN** a synthetic signal is an affine function of log market capitalization
- **THEN** neutralization removes that component and does not attribute its raw correlation to an independent residual signal

#### Scenario: Short history cannot form a style exposure
- **WHEN** the trailing exposure history is incomplete
- **THEN** affected residual observations are excluded and their unavailable coverage is recorded without future filling

#### Scenario: Missing residual evidence is distinct from zero
- **WHEN** residual IC is unavailable rather than measured as zero
- **THEN** STYLE_BETA_DRIFT is not inferred from its placeholder and acceptance remains blocked
- **AND** available residual IC measured as zero remains eligible for symptom classification

### Requirement: Cost and tradability metrics disclose missing inputs

The evaluator SHALL report Top-N turnover and diagnostic gross/net performance using a fixed, documented alignment and fee convention when inputs permit calculation. Execution-state-dependent metrics MUST require the corresponding next-open auxiliary flags; historical day-t flags MUST NOT substitute for them. Unavailable cost or tradability metrics SHALL be null and explained.

#### Scenario: Only the causal feature whitelist is available
- **WHEN** next-open matching flags are absent
- **THEN** tradable RankIC and limit-related IC loss are null with an explicit explanation
- **AND** any computed daily rebalanced portfolio return is identified as a diagnostic estimate

#### Scenario: Costs reduce a fixed portfolio return
- **WHEN** holdings and gross returns stay fixed and fees increase
- **THEN** estimated net returns cannot increase

#### Scenario: A held return is missing inside the trading window
- **WHEN** a holding lacks its one-day label on the initial or an intermediate trading day
- **THEN** its turnover and estimated trading fees are still accounted for
- **AND** gross/net annual performance and Sharpe are unavailable with an explanation instead of reporting free trading

### Requirement: Distribution and long-side diagnosis

The evaluator SHALL report IC/RankIC divergence, factor distribution shape, date-local 5/10-quantile return monotonicity and long/short excess contribution where estimable. Ties SHALL not be arbitrarily split by security identifier to manufacture groups, and unavailable quantile comparisons SHALL be disclosed.

#### Scenario: Insufficient unique values for quantiles
- **WHEN** a date lacks enough distinct factor values for a requested quantile count
- **THEN** it is excluded from that quantile calculation and no fabricated monotonicity is reported

#### Scenario: Performance comes only from the short side
- **WHEN** the bottom quantile underperforms but the top quantile has no positive excess return
- **THEN** the configured positive-long gate fails regardless of headline absolute IC

### Requirement: Redundancy and originality proxy statistics

The evaluator SHALL report the maximum mean absolute daily cross-sectional correlation with supplied pool and Alpha158 signals and identify the matching factor deterministically. An empty pool SHALL have zero redundancy; absent or unusable Alpha158 inputs SHALL produce null similarity with an explanation. Alpha158 similarity SHALL be monitoring-only and MUST NOT independently reject a candidate.

#### Scenario: Duplicate and inverted pool factors
- **WHEN** a supplied pool factor equals the candidate or its negative on valid observations
- **THEN** the reported pool correlation is approximately 1 and the redundancy gate fails at the default threshold

#### Scenario: High Alpha158 similarity without pool duplication
- **WHEN** Alpha158 similarity is high but every actual acceptance condition passes
- **THEN** the candidate is not rejected solely because of Alpha158 similarity

### Requirement: Configured symptoms fitness and acceptance

The evaluator SHALL use the existing configuration to generate the 15 shared symptom types, an additive fitness breakdown and all existing gate fields with reasons. Missing or failed sandbox evidence and unavailable required metrics MUST prevent acceptance. The default gate SHALL require consistent direction, threshold IC/ICIR/residual IC, positive long excess and strictly subthreshold pool correlation.

#### Scenario: Exact threshold behavior
- **WHEN** required IC, ICIR or residual IC equals its configured minimum
- **THEN** that minimum condition passes
- **AND** pool correlation equal to its maximum fails the strict upper-bound condition

#### Scenario: Missing sandbox evidence
- **WHEN** diagnosis is requested without a sandbox report
- **THEN** metrics can be calculated for research, but sandbox evidence is marked missing and the acceptance gate fails

#### Scenario: Display text changes independently
- **WHEN** a report summary or displayed gate reasons are translated or edited
- **THEN** symptom and acceptance decisions remain determined by structured evidence and metrics

#### Scenario: Deterministic report round-trip
- **WHEN** identical valid inputs are evaluated twice and the report is JSON round-tripped
- **THEN** reports agree, all required numbers remain finite and optional unavailable values remain null
