# Spec Delta

## Purpose

为因子生成代码提供可复现的时序和横截面算子，统一滚动窗口、分组、缺失值与退化输入的语义，使不同证券之间不串数据，且每个时点的信号只依赖当时已知信息。

## ADDED Requirements

### Requirement: Compatible causal operator interface

The operator library SHALL implement all 28 public operators in the existing shared contract, preserve their signatures and exports, and return numeric signals with the original index and row order. Inputs MUST have unique, ascending `(datetime, instrument)` indices; multi-input operators MUST reject unequal indices rather than silently realign them.

#### Scenario: Interleaved instruments remain separate
- **WHEN** a rolling mean is computed for two securities with interleaved rows and very different price levels
- **THEN** each result uses only that security's past and current observations and preserves the input row order

#### Scenario: Misaligned or duplicate indices are rejected
- **WHEN** an input has duplicate index entries or two operands have different indices
- **THEN** the operation raises a descriptive validation error before calculation

### Requirement: Validated trailing windows and delays

Time-series windows SHALL be positive integers and delays SHALL be nonnegative integers, excluding booleans. Windowed statistics SHALL require a complete finite trailing window and emit missing values during warmup. Delays and differences SHALL support zero and MUST NOT reference later observations.

#### Scenario: Zero and negative delay
- **WHEN** delay or difference is requested with zero
- **THEN** delay returns the original values and difference returns zero at finite observations
- **AND** a negative, nonintegral or boolean delay is rejected

#### Scenario: Future data changes do not affect history
- **WHEN** later values are appended or modified after a fixed date
- **THEN** every previously computed time-series value through that date remains unchanged

### Requirement: Rolling statistics have fixed numerical conventions

Rolling standard deviation, covariance, skewness and excess kurtosis SHALL use the documented sample-statistic conventions. Rolling rank SHALL rank the current observation within its trailing window using average ranks for ties and percentile normalization. Zero-variance denominators SHALL produce missing values rather than infinity.

#### Scenario: Tied trailing ranks
- **WHEN** the current value is tied with another value within a complete window
- **THEN** its percentile rank equals the average tied rank divided by the window length

#### Scenario: Constant explanatory variable
- **WHEN** a rolling beta, correlation or z-score has a zero-variance denominator
- **THEN** the affected result is missing and no infinite numeric result is emitted

### Requirement: Regression and temporal weighting semantics

Rolling beta SHALL estimate the slope of the first argument on the second with an intercept; rolling OLS residual SHALL return the current dependent value minus its fitted value. Linear decay SHALL assign increasing weights from oldest to newest. EMA and fractional differencing SHALL be trailing and use fixed, documented initialization and finite-window weights.

#### Scenario: Known affine relation
- **WHEN** `y = 2*x + 3` has a complete nonconstant trailing window
- **THEN** `ts_beta(y, x, window)` returns 2 and `ts_ols_resid(y, x, window)` returns approximately zero

#### Scenario: Linear temporal decay
- **WHEN** a complete three-observation window contains 1, 2 and 3 in chronological order
- **THEN** its linear decay equals `(1*1 + 2*2 + 3*3) / 6`

### Requirement: Extrema position and fractional difference semantics

Rolling extrema positions SHALL report the zero-based position counted from the oldest observation, selecting the most recent occurrence on ties. Fractional differencing SHALL use exactly the requested trailing window; a finite nonnegative order is required and order zero SHALL preserve the finite input values.

#### Scenario: Tied maximum position
- **WHEN** a trailing window is `[5, 2, 5]`
- **THEN** its argmax position is 2

#### Scenario: Fractional difference order zero
- **WHEN** fractional differencing is requested with order zero and a valid positive window
- **THEN** it returns the finite input values without introducing a future dependency

### Requirement: Cross-sectional and industry-local transforms

Cross-sectional transforms SHALL group by date and industry transforms SHALL additionally group by the supplied industry. Ranks SHALL use average ties and percentile normalization; z-scores SHALL use population standard deviation. Missing observations SHALL be excluded from group statistics and remain missing in their output rows.

#### Scenario: Industry groups do not mix
- **WHEN** industry demeaning is applied to two industries on two dates
- **THEN** each output subtracts only the mean of its own date and industry

#### Scenario: Singleton cross section
- **WHEN** a date has only one valid observation
- **THEN** its percentile rank is 1, its demeaned value is zero and its z-score is missing

### Requirement: Weighted means and robust clipping

Weighted means SHALL exclude missing signal/weight pairs, reject finite negative weights, and broadcast the valid group's weighted mean to its members with valid pairs. A zero total weight SHALL produce missing values. MAD clipping SHALL be date-local, preserve missing rows and leave finite values unchanged when the group MAD is zero.

#### Scenario: Weighted group mean
- **WHEN** a group contains signals `[1, 3]` with weights `[1, 3]`
- **THEN** both valid rows receive 2.5

#### Scenario: Invalid weights
- **WHEN** a group has only zero or missing weights
- **THEN** its output is missing
- **AND** any finite negative weight causes a validation error

### Requirement: Stable cross-sectional residualization

Neutralization SHALL regress each date's valid signal on an intercept, industry indicators, log market capitalization and any optional exposures; simple residualization SHALL regress on an intercept and its supplied explanatory signal. Missing covariates SHALL leave missing residuals. Rank-deficient designs SHALL use a stable least-squares solution without emitting infinities.

#### Scenario: Removing a known linear exposure
- **WHEN** the dependent signal equals a nonconstant explanatory signal times 3 plus an intercept
- **THEN** the valid cross-sectional residuals are approximately zero

#### Scenario: Missing exposure row
- **WHEN** a security lacks an industry, market-cap exposure or optional regressor
- **THEN** it is excluded from that date's regression and its residual remains missing

#### Scenario: An extra exposure has a different index
- **WHEN** any exposure in a sequence has missing rows or reversed order
- **THEN** neutralization rejects that input before concatenation can silently align it
