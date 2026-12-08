# Spec Delta

## Purpose

在返回因子信号之前，对生成的 Python 代码执行静态能力审查、进程资源约束、动态防前视和健康检查，将失败原因交还编码 Agent。此能力面向本地研究代码的限制与审计，不作为恶意多租户代码执行的强隔离服务。

## ADDED Requirements

### Requirement: Static checks precede generated-code execution

The sandbox SHALL validate syntax, the factor entry point and a restricted syntax/call policy before executing generated code. It MUST reject unknown imports, filesystem/network/process APIs, dynamic evaluation, reflection, private attributes and indirect access to unapproved capabilities, including through otherwise allowed scientific libraries.

#### Scenario: Approved numerical imports
- **WHEN** a factor imports approved numerical modules and returns a causal numeric signal
- **THEN** static checking accepts its supported syntax and records complexity metrics

#### Scenario: An allowed library exposes an unsafe helper
- **WHEN** code calls a file reader, writer, pickle loader, dynamic evaluator or process helper through Pandas or NumPy
- **THEN** static checking rejects it before execution with an actionable violation

#### Scenario: Reflection and import aliases cannot bypass restrictions
- **WHEN** code uses dunder traversal, `getattr`, a dynamic import, a callable alias or an unapproved module member to reach a forbidden capability
- **THEN** the code is rejected rather than assuming that the import whitelist alone makes it safe

### Requirement: Static lookahead and trivial revision detection

The checker SHALL reject negative or unresolved shifts/differences/percentage-change periods, backward filling, centered windows, reverse slicing and reductions over the entire time panel. It SHALL report AST size, depth, numeric constants and parent structural distance, and reject revisions that change only numeric constants.

#### Scenario: Direct and disguised negative shift
- **WHEN** periods are `-1`, an expression that cannot be proven nonnegative, or a negative keyword argument
- **THEN** the factor fails static lookahead checking

#### Scenario: Constant-only parent revision
- **WHEN** a child differs from its parent only by replacing a numeric window or coefficient
- **THEN** the report marks the constant-only change and fails that revision
- **AND** a genuinely different structure is measured without being classified as constant-only

#### Scenario: Optional source comparison is unavailable
- **WHEN** no parseable source formula is supplied
- **THEN** source AST distance is null rather than a fabricated number

#### Scenario: Conditional lookahead outside the dynamic sample
- **WHEN** a branch checks for a future date in the entire panel or extracts a dated/positional scalar from market data
- **THEN** static checking rejects the code before any worker runs, even when that branch would be absent from the sampled dates

#### Scenario: Row-wise conditions preserve the panel
- **WHEN** a factor uses pointwise conditions with `where` or `mask` and approved causal operators
- **THEN** supported causal expressions remain accepted without scalar or row-index extraction

#### Scenario: Leakage occurs beyond the sampled prefix
- **WHEN** code uses positional or keyword backward fill in pct_change, full-panel matrix multiplication, or a date key transformed to merge different dates
- **THEN** static checking rejects it even if the leak occurs after the dynamic split or beyond the first 200 dates
- **AND** only unchanged date keys or value-preserving copies prove date-local grouping

### Requirement: Only causal feature data reaches factor code

The sandbox SHALL expose only the 13 shared causal fields, validate the panel index and primitive field values, and remove unrelated metadata before handing a private copy to the factor. It MUST NOT expose labels, auxiliary matching flags, caller-owned mutable state or API credentials.

#### Scenario: Auxiliary data and metadata are present
- **WHEN** the caller provides labels or next-open flags as extra columns and metadata containing external paths
- **THEN** the worker receives only the causal field whitelist with cleared metadata
- **AND** the caller's frame remains unchanged after execution

### Requirement: Resource-bounded process execution

Generated code SHALL execute only in disposable child processes with one overall wall-clock deadline, CPU limits where supported and supervised memory use. Timeout, memory exhaustion, crashes and unsupported resource supervision SHALL return a failed report and no signal. All child processes and IPC resources MUST be reaped on every outcome.

#### Scenario: Small syntax tree causes excessive helper expansion
- **WHEN** repeated helper calls expand the analyzer's work exponentially
- **THEN** a bounded static work budget or the shared deadline stops analysis before any worker starts

#### Scenario: Runaway factor computation
- **WHEN** an accepted program exceeds the configured timeout during execution or dynamic checks
- **THEN** the worker is terminated and joined, the report records a timeout and no partial signal is returned

#### Scenario: Memory budget is exceeded
- **WHEN** the worker exceeds its configured enforced or supervised memory budget
- **THEN** the run fails, the worker is cleaned up and the parent remains usable for another factor

#### Scenario: Required supervision is unavailable
- **WHEN** the platform cannot establish the documented resource controls
- **THEN** execution fails with an explicit unsupported-platform or resource-limit error instead of silently running without limits

### Requirement: Dynamic causality checking

For a deterministic sample and split date, the checker SHALL compare historical output from full, truncated and future-perturbed inputs, including perturbation of future boolean state fields. Comparisons SHALL use the configured absolute tolerance, zero relative tolerance and equal missing values, and require finite comparable observations.

#### Scenario: Causal factor survives future perturbation
- **WHEN** only data strictly after the split date changes
- **THEN** the prefix of a causal factor is unchanged and both dynamic checks pass

#### Scenario: Hidden future dependency changes the prefix
- **WHEN** truncation or future perturbation changes a historical value
- **THEN** dynamic checking fails and reports the first divergent date and maximum finite absolute difference when available

#### Scenario: No informative overlap exists
- **WHEN** the sample is too short, its historical result is all missing, or no valid split exists
- **THEN** checking fails explicitly instead of accepting an empty or all-missing comparison

#### Scenario: Public dynamic-check entry point is used directly
- **WHEN** a caller requests only a dynamic leakage check
- **THEN** static checks and bounded child execution still apply and generated code never executes in the caller process

### Requirement: Output health and bounded warmup

Accepted output SHALL be a real numeric Series whose index exactly matches the supplied panel, with no infinities, sufficient configured finite coverage and nonconstant daily cross sections. Standalone health checks SHALL measure the supplied rows without silently dropping them. Any sandbox warmup exclusion MUST be independently justified and bounded, never inferred solely from arbitrary missing output.

#### Scenario: Wrong shape or reordered result
- **WHEN** a factor returns a scalar, DataFrame, complex/object/bool values, or a reordered or shortened index
- **THEN** execution fails output validation with no signal

#### Scenario: Constant or mostly missing signal
- **WHEN** daily cross-sectional variation is below the configured threshold or coverage is insufficient
- **THEN** the health report records the violating conditions and the sandbox fails

#### Scenario: Known trailing warmup
- **WHEN** statically supported trailing operators justify a bounded initial warmup and a nonempty mature region remains
- **THEN** only that justified prefix is excluded from coverage and variance checks, while the returned Series retains the entire original index

#### Scenario: Finite output overflows a derived statistic
- **WHEN** finite signal values cause a daily standard deviation to become nonfinite
- **THEN** health checking fails with finite report fields that survive JSON round-trip

### Requirement: Stable result and failure contract

Execution SHALL return the existing `(Series | None, SandboxReport)` contract with stage-specific reports and bounded error messages. Only a factor passing all required stages SHALL receive a signal and `passed=true`; no failure SHALL silently fall back to a mock result.

#### Scenario: Failure round-trip
- **WHEN** a syntax, execution, leakage or health error is serialized and restored
- **THEN** its stage, available metrics and useful error details survive the existing report schema
- **AND** the returned signal is null
