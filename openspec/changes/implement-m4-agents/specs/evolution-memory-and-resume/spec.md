# evolution-memory-and-resume Specification

## Purpose

Defines durable JSONL and JSON experiment artifact persistence, fine-grained and terminal event stream emission, rule-based experience retrieval, soft chapter coverage tracking, and node-level `--resume` recovery with sandbox pool reconstruction for BookAlpha M4.

## ADDED Requirements

### Requirement: Durable JSONL and JSON artifact persistence with checkpoint ordering
The persistence module SHALL append validated `EvolutionNode`, `ExperienceEntry`, and `EventRecord` lines to their respective JSONL files, atomically rewrite `chapter_coverage.json`, `usage.json`, and `manifest.json`, and MUST persist node and event records before advancing `RunManifest.last_event_id` and `resume_from_node_id`.

#### Scenario: Round-trip persistence of evolution artifacts
- **WHEN** `append_evolution_node`, `append_experience_entry`, `append_event`, and `update_chapter_coverage` write records into a run directory
- **THEN** `load_evolution_tree`, `load_experience_memory`, and model deserialization return identical Pydantic records in write order without corrupting existing lines

#### Scenario: Manifest completion clears resume cursor
- **WHEN** an evolution run reaches `evaluated == budget` and finalizes cleanly
- **THEN** `manifest.json` is written with `is_mock=False`, `status="completed"`, `last_event_id` equal to the final `finish` event ID, and `resume_from_node_id=None`

### Requirement: Fine-grained stage and terminal EventRecord streaming
The system SHALL emit strictly schema-valid `EventRecord` entries (`run_status`, `node_status`, `gate_evaluated`) covering run start/finish, fine-grained agent/sandbox stage transitions (`hypothesis`, `critic_review`, `coding`, `sandbox`, `revision_plan`), gate evaluation (`diagnosing`), and terminal node persistence (`decision`), while supporting an optional live event callback for downstream SSE streaming.

#### Scenario: Live stage progress and terminal events obey v1 schema
- **WHEN** a candidate progresses through hypothesis generation, Critic review, coding, sandbox validation, diagnosis, and decision
- **THEN** every emitted event passes `EventRecord` validation with unique monotonic `event_id`, non-null `node_id` on all `node_status`/`gate_evaluated` records, and matching `payload` types

#### Scenario: Event callback receives real-time events in persistence order
- **WHEN** a caller supplies an `on_event` callback to the single-seed or evolution runner
- **THEN** the callback is invoked synchronously with each `EventRecord` in the exact order appended to `events.jsonl`

### Requirement: Rule-based experience memory injection and soft chapter coverage aggregation
The memory layer SHALL rank historical `ExperienceEntry` records by factor-family match, decay-symptom overlap, fitness impact magnitude, and recency for context injection (stripping symptom tags when `use_6d_diagnosis=False`), and SHALL aggregate per-chapter `explored_count`, `accepted_count`, and `acceptance_rate` into `chapter_coverage.json` as a soft anti-clustering hint.

#### Scenario: Relevant past lessons injected into Diagnostician context
- **WHEN** `experience_memory.jsonl` contains entries across multiple factor families and symptoms
- **THEN** the memory selector returns the top-K most relevant entries matching the active factor family and symptom tags, omitting symptom labels when `use_6d_diagnosis=False`

#### Scenario: Chapter coverage tracks exploration and acceptance rates
- **WHEN** nodes citing chapters from `alpha_idea` or `remediation` complete with `ACCEPTED` or non-accepted outcomes
- **THEN** `chapter_coverage.json` reflects accurate `explored_count`, `accepted_count`, and `acceptance_rate = accepted_count / explored_count` for each `(library_type, book, chapter)` key

### Requirement: Node-level checkpoint recovery and sandbox pool reconstruction on resume
When `run_evolution_loop(..., resume=True)` is invoked on an interrupted run directory, it SHALL validate configuration snapshot compatibility, reload all persisted state and event counters, reconstruct `pool_factors` by re-executing previously `ACCEPTED` nodes in the sandbox, and resume an unfinished seed from `resume_from_node_id` or start the next seed.

#### Scenario: Resuming an interrupted run mid-seed without duplicating nodes or events
- **WHEN** a run fails or pauses after persisting an iteration-0 `REFINED` or `REVERTED` node (`iteration < max_iter_per_seed - 1`) and is restarted with `resume=True`
- **THEN** the driver reloads `evolution_tree.jsonl`, `experience_memory.jsonl`, `chapter_coverage.json`, `usage.json`, and `events.jsonl`, continues event IDs monotonically, rebuilds `pool_factors` via sandbox re-execution of accepted nodes' `code` scaled by `signal_sign`, and continues refinement from that seed's best node until `evaluated == budget`

#### Scenario: Config mismatch rejected on resume
- **WHEN** `resume=True` is invoked with a configuration whose `ablation_name`, split dates, or `random_seed` conflicts with `config_snapshot.yaml`, or whose `budget` is smaller than `manifest.evaluated`
- **THEN** the driver raises a `ValueError` before mutating any persisted run files

#### Scenario: Resuming an already completed run is idempotent
- **WHEN** `resume=True` is invoked on a run whose `manifest.status == "completed"` and `manifest.evaluated >= config.evolution.budget`
- **THEN** the driver leaves all persisted artifacts untouched and returns the existing run directory path
