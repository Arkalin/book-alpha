# evolution-orchestration Specification

## Purpose

Defines the single-seed multi-agent evolution state machine, outer equal-budget experiment loop, two-layer decoupled Critic verification, sandbox self-repair, deterministic gate and Keep-or-Revert branching, four-way ablation isolation, failure circuit breaking, and CLI execution for BookAlpha M4.

## ADDED Requirements

### Requirement: Single-seed state graph and outer budget-controlled driver
The orchestration layer SHALL separate the single-seed lifecycle (`Researcher → Critic → Coder → Sandbox → Diagnostics → Diagnostician` loop) from the outer budget driver `run_evolution_loop(config, *, exp_id, resume=False)`, and MUST never load `SplitMode.TEST` data during evolution.

#### Scenario: Budget counts only Valid quantitative evaluations
- **WHEN** an evolution run encounters Critic rejections and Sandbox failures alongside evaluated candidates under `budget=B`
- **THEN** `evaluated` increments strictly when a candidate produces a `DiagnosisReport`, and the outer loop stops once `evaluated == B`

#### Scenario: Single-seed graph can be invoked independently for live demo streaming
- **WHEN** a caller builds the single-seed graph via `build_evolution_graph` and runs one seed with an event callback
- **THEN** the graph executes up to `max_iter_per_seed` iterations for that seed and streams lifecycle events without running a full multi-seed experiment

#### Scenario: Rejecting unsafe experiment identifiers before writing
- **WHEN** `run_evolution_loop` is called with an empty `exp_id`, path traversal segments (such as `../escape`), or an existing directory while `resume=False`
- **THEN** it raises a `ValueError` or `FileExistsError` before creating or modifying files on disk

### Requirement: Deterministic exploration quota scheduling
When idea RAG is enabled, the outer driver SHALL assign each new seed an exploration mode (`single_source`, `cross_synthesis`, or `first_principles`) deterministically from `config.base.random_seed` and `config.evolution.exploration_quotas` so aggregate proportions match configured quotas even at small budgets.

#### Scenario: Quota distribution matches configuration deterministically
- **WHEN** two runs start with identical `random_seed` and `exploration_quotas` (`0.45 / 0.30 / 0.25`)
- **THEN** they schedule the exact same sequence of exploration modes across seeds and match target mode counts within rounding tolerance

### Requirement: Two-layer decoupled Critic review with deterministic source pre-fetching
Before invoking `Critic`, the system SHALL deterministically fetch full raw source context via `get_chapter_context(..., include_raw_formula=True)` for every `SourceClaim` in a `HypothesisSpec` or `RevisionPlan`, and SHALL route rejected initial proposals back to `Researcher` and rejected revision plans back to `Diagnostician` up to `max_critic_retries`.

#### Scenario: Unresolvable citation flagged before or during Critic grounding
- **WHEN** a proposal cites a `chunk_id` that cannot be resolved by `get_chapter_context`
- **THEN** the proposal is rejected with `reject_reason_category="citation_hallucination"` and actionable grounding feedback

#### Scenario: Revision plan rejected by Critic returns to Diagnostician
- **WHEN** `Critic` rejects a `RevisionPlan` (for example with `reject_reason_category="param_tweaking"`) and retry budget remains
- **THEN** the state machine routes back to `Diagnostician` (not `Researcher`) with the Critic feedback to produce a revised structural plan

### Requirement: Full audit persistence of rejected and sandbox-failed attempts
Every Critic rejection attempt and every failed Coder sandbox execution attempt SHALL be persisted as an independent `EvolutionNode` (`REJECTED` or `SANDBOX_FAILED`) attached under the same `parent_id`, terminating the seed as `ABANDONED` when Critic retries are exhausted or `SANDBOX_FAILED` when Coder retries are exhausted.

#### Scenario: Critic rejects first draft and approves rewrite
- **WHEN** a seed's first hypothesis draft is rejected by `Critic` and the rewritten second draft is approved and evaluated
- **THEN** `evolution_tree.jsonl` contains both the `REJECTED` draft node (preserving `critic_review` and `reject_reason_category`) and the approved sibling node sharing the same `parent_id`

#### Scenario: Coder repairs sandbox failure within retry limit
- **WHEN** `Coder` produces code that fails sandbox checks on attempt 1 and succeeds on attempt 2 using the sandbox traceback and divergent date
- **THEN** `evolution_tree.jsonl` records the attempt 1 `SANDBOX_FAILED` sibling node (without incrementing `evaluated`) and the attempt 2 evaluated node

### Requirement: Deterministic acceptance gate and Keep-or-Revert branching
After diagnosis, a candidate passing `diagnosis.gate.passed` SHALL be accepted immediately without invoking `Diagnostician` (adding `signal * diagnosis.signal_sign` to the accepted pool); a candidate failing the gate with worse `fitness_score` than the seed's best node SHALL deterministically be marked `REVERTED` and revert the refinement base to the best node.

#### Scenario: Gate-passing candidate auto-accepts and updates factor pool
- **WHEN** an evaluated candidate returns `diagnosis.gate.passed == True`
- **THEN** the node is persisted with `action=ACCEPT` and `status=ACCEPTED`, its sign-aligned signal is registered in `pool_factors` for subsequent redundancy checks, and the seed terminates without calling `Diagnostician`

#### Scenario: Degraded refinement triggers deterministic Revert branch
- **WHEN** iteration `k >= 1` fails the acceptance gate and yields `fitness_score < best_node.fitness_score`
- **THEN** the degraded node is marked `status=REVERTED`, `Diagnostician` is locked to `base_node=best_node`, and the subsequent child node records `parent_id=best_node.node_id`, `base_node_id=best_node.node_id`, `reverted_from=degraded_node.node_id`, and `code_diff` against `best_node.code`

#### Scenario: Gate-failing candidate cannot be accepted by Diagnostician
- **WHEN** `diagnosis.gate.passed == False` and `Diagnostician` returns `decision="ACCEPT"`
- **THEN** the runtime rejects the invalid decision and enforces non-acceptance (abandoning or retrying refinement)

### Requirement: Strict four-way ablation isolation
The orchestration layer SHALL enforce the exact tool, derivation, and prompt-visibility constraints defined by `use_idea_rag`, `use_remediation_rag`, `use_6d_diagnosis`, and `max_iter_per_seed` across `full`, `no_rag`, `no_evolution`, and `no_diagnosis` runs while still persisting complete `DiagnosisReport` artifacts for downstream analysis.

#### Scenario: no_rag disables RAG and forces first-principles derivation
- **WHEN** `use_idea_rag=False` and `use_remediation_rag=False`
- **THEN** neither `Researcher` nor `Diagnostician` receives RAG tools, all hypotheses and revisions use `derivation_type="first_principles"` with empty `source_claim`, and `Critic` skips Layer 1 source grounding

#### Scenario: no_evolution performs single-step sampling without Diagnostician
- **WHEN** `max_iter_per_seed == 1`
- **THEN** each seed evaluates at most one candidate, marks gate-passing nodes `ACCEPTED` and gate-failing nodes `ABANDONED`, and never invokes `Diagnostician`

#### Scenario: no_diagnosis masks 6D diagnostics and disables Diagnostician RAG tools
- **WHEN** `use_6d_diagnosis=False` and `use_remediation_rag=False` with `max_iter_per_seed > 1`
- **THEN** full `DiagnosisReport` is still saved on `EvolutionNode`, but `Diagnostician` receives only coarse metrics (Train/Valid IC, RankIC, RankICIR, Net Sharpe, fitness score, gate pass/fail), zero RAG tools (excluding both `search_remediation` and `search_alpha_ideas`), and symptom-stripped experience lessons while retaining Keep-or-Revert

### Requirement: Fail-fast fault handling and non-evaluation circuit breaker
When an LLM call still fails after configured retries or when consecutive seeds finish without incrementing `evaluated` beyond the circuit-breaker threshold, the driver SHALL persist current progress with `manifest.status="failed"` (or `"paused"` on `KeyboardInterrupt`) and terminate cleanly for `--resume`.

#### Scenario: Exhausted LLM retries checkpoint and fail fast
- **WHEN** an agent LLM request fails permanently after `max_retries`
- **THEN** the driver saves `usage.json`, `chapter_coverage.json`, a `run_status` failure event, and `manifest.json` (`status="failed"`, preserving `resume_from_node_id`) before raising the error

#### Scenario: Consecutive non-evaluated seeds trigger circuit breaker
- **WHEN** five consecutive seeds terminate via Critic rejection or Sandbox failure without incrementing `evaluated`
- **THEN** the driver stops the loop, marks `manifest.status="failed"`, and emits a `run_status` failure event explaining the circuit-breaker trip

### Requirement: Runnable evolution CLI entry point
`scripts/run_evolution.py` SHALL load `.env` variables, parse `--config`, `--budget`, `--exp-id`, and `--resume`, apply overrides via `load_experiment_config`, configure logging, and invoke `run_evolution_loop`.

#### Scenario: Executing CLI with budget override and auto-generated exp_id
- **WHEN** a user runs `python scripts/run_evolution.py --config configs/ablations/full.yaml --budget 9` without `--exp-id`
- **THEN** the script generates a safe timestamped `exp_id`, runs the evolution loop with `evolution.budget=9`, and exits with code `0` on completion

#### Scenario: Resuming without exp_id rejected cleanly
- **WHEN** a user runs `python scripts/run_evolution.py --resume` without supplying `--exp-id`
- **THEN** the CLI exits with a non-zero status and an explicit error stating that `--exp-id` is required for `--resume`
