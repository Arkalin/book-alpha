# Tasks

## 1. Runtime Utilities (`src/bookalpha/utils/`)

- [x] 1.1 Implement `src/bookalpha/utils/diff.py` (`compute_code_diff` via `difflib.unified_diff`) and `src/bookalpha/utils/logging.py` (`configure_logging` with level normalization, stderr handler, and optional `log_file` parent creation); add unit tests in `tests/utils/test_diff_and_logging.py` and verify `pytest tests/utils/test_diff_and_logging.py` passes.
- [x] 1.2 Implement `src/bookalpha/utils/usage.py` (`record_role_usage` and atomic `save_usage_summary` without any built-in pricing table, accumulating explicit `estimated_cost_usd` only when provided) plus a helper to load existing `usage.json` for `--resume`; add unit tests in `tests/utils/test_usage.py` verifying per-role/total sums and JSON round-trip and confirm `pytest tests/utils/test_usage.py` passes.
- [x] 1.3 Implement `src/bookalpha/utils/llm.py` (`create_llm_client(config, *, role)` and `RoleLLMClient`) with lazy `openai`/`tenacity` imports, env-var credential checks, exponential-backoff retries on transient API errors, bounded multi-turn ReAct tool-calling loop, multi-stage JSON extraction + Pydantic validation with bounded schema-correction retries, and usage callback hooks; add unit tests in `tests/utils/test_llm.py` using fake transport responses (transient retries, tool loop cap, fenced/malformed JSON recovery, missing env var, unknown role) and confirm `pytest tests/utils/test_llm.py` passes.

## 2. Versioned Role Prompts (`src/bookalpha/agents/prompts/`)

- [x] 2.1 Replace `src/bookalpha/agents/prompts.py` with package `src/bookalpha/agents/prompts/__init__.py` (`get_role_prompt(role, *, version="v1")`, backed by `importlib.resources.files`) and author `v1/researcher.md`, `v1/critic.md`, `v1/coder.md`, and `v1/diagnostician.md` in Chinese instructions with English schema, field (`AVAILABLE_FIELDS`), operator (all 28 `quant_ops`), and enum identifiers; verify `get_role_prompt` loads all four roles cleanly and rejects unknown roles/versions.
- [x] 2.2 Add unit tests in `tests/agents/test_prompts.py` verifying prompt retrieval for all 4 roles, presence of required schema/field/operator constraints, invalid role/version errors, and zero eager heavy imports; verify `pytest tests/agents/test_prompts.py tests/contracts/test_entrypoints.py` passes.

## 3. Evolution Memory, Event Persistence & Coverage (`src/bookalpha/agents/memory.py`)

- [x] 3.1 Implement `src/bookalpha/agents/memory.py` covering `append_evolution_node`, `load_evolution_tree`, `append_experience_entry`, `load_experience_memory`, `update_chapter_coverage`, and `append_event`, plus internal helpers for atomic `manifest.json` writes, loading `events.jsonl`/`chapter_coverage.json`/`manifest.json`, rule-based top-K experience selection (with symptom masking for `no_diagnosis`), and chapter coverage aggregation across `(library_type, book, chapter)`.
- [x] 3.2 Add unit tests in `tests/agents/test_memory.py` verifying JSONL append/reload ordering, atomic JSON writes, manifest completion cursor clearing, experience ranking and `no_diagnosis` symptom stripping, and chapter acceptance-rate calculation; verify `pytest tests/agents/test_memory.py` passes.

## 4. Roles, Deterministic Scheduling & Single-Seed LangGraph (`src/bookalpha/agents/{services,state,roles,graph}.py`)

- [x] 4.1 Implement `src/bookalpha/agents/services.py` (`EvolutionServices` default-wired to real `bookalpha.{data,rag,sandbox,diagnostics,utils}` without importing `bookalpha.testing`) and `src/bookalpha/agents/state.py` (`SeedGraphState`, `RuntimeContext`, deterministic stratified exploration quota scheduler, and node-ID generator); add unit tests in `tests/agents/test_scheduler.py` verifying deterministic quota ratios across small (`9`) and full (`50`) budgets and confirm `pytest tests/agents/test_scheduler.py` passes.
- [x] 4.2 Implement `src/bookalpha/agents/roles.py` for the four roles (`Researcher`, two-layer decoupled `Critic` with deterministic `get_chapter_context` pre-fetching and unresolvable-citation interception, `Coder` with Python code extraction and sandbox traceback repair context, and `Diagnostician` with full vs `no_diagnosis` coarse-view masking and ablation-aware tool binding); add unit tests in `tests/agents/test_roles.py` covering each role's prompt context, tool list, citation hallucination interception, and `no_diagnosis` masking, confirming `pytest tests/agents/test_roles.py` passes.
- [x] 4.3 Implement `build_evolution_graph(config, *, services=None, on_event=None)` in `src/bookalpha/agents/graph.py` as a lazy-loaded LangGraph `StateGraph` for the single-seed lifecycle (handling iter-0 vs mid-seed resume entry, Critic rejection routing to `Researcher` for iter 0 and `Diagnostician` for iter ≥ 1, per-attempt `REJECTED`/`SANDBOX_FAILED` sibling node persistence under shared `parent_id`, deterministic `gate.passed == True` auto-`ACCEPT`, deterministic Keep-or-Revert branching with `parent_id=best_node`, `base_node_id=best_node`, `reverted_from=degraded_node`, and fine-grained + terminal `EventRecord` emission); add single-seed graph tests in `tests/agents/test_single_seed_graph.py` using `bookalpha.testing` via monkeypatch/DI and fake LLM clients and verify `pytest tests/agents/test_single_seed_graph.py` passes.

## 5. Outer Experiment Loop, Ablations, Fault Handling & Node-Level Resume

- [x] 5.1 Implement `run_evolution_loop(config: ExperimentConfig, *, exp_id: str, resume: bool = False) -> Path` in `src/bookalpha/agents/graph.py` (preserving exact signature parity with `bookalpha.testing.demo.run_evolution_loop`), covering `exp_id` validation, `SplitMode.EVOLUTION` data/label/Alpha158 loading, `config_snapshot.yaml` export, budget counting strictly on Valid evaluations, four-way ablation behavior (`full`, `no_rag`, `no_evolution`, `no_diagnosis`), durable checkpoint ordering (nodes/events before manifest), fail-fast persistence on exhausted LLM retries and `KeyboardInterrupt` (`paused`), and the 5-consecutive non-evaluated seed circuit breaker.
- [x] 5.2 Implement node-level `--resume` recovery in `run_evolution_loop` (snapshot compatibility validation, idempotent completed-run check, reloading tree/memory/coverage/usage/event sequence, rebuilding `pool_factors` by re-executing previously `ACCEPTED` nodes in the sandbox scaled by `signal_sign`, and resuming unfinished `REFINED`/`REVERTED` seeds from `resume_from_node_id` or advancing to the next seed).
- [x] 5.3 Add comprehensive offline pipeline tests in `tests/agents/test_evolution_loop.py` covering all 4 ablation configs (`full`, `no_rag`, `no_evolution`, `no_diagnosis`), budget enforcement with Critic/Sandbox failures, Keep-or-Revert branching and `code_diff` verification, mid-seed and post-crash `--resume` recovery (including `pool_factors` rebuild and config-mismatch rejection), exhausted LLM failure checkpointing, circuit-breaker trip, and `on_event` live callback ordering; verify `pytest tests/agents/test_evolution_loop.py` passes.

## 6. CLI Entry Point (`scripts/run_evolution.py`)

- [x] 6.1 Implement `scripts/run_evolution.py` (`--config`, `--budget`, `--exp-id`, `--resume`, `.env` loading via `python-dotenv`, safe auto-generated `exp_id` for fresh runs, explicit error when `--resume` lacks `--exp-id`, logging setup, and invoking `run_evolution_loop`); add CLI tests in `tests/agents/test_run_evolution_cli.py` covering argument parsing, override forwarding, missing `--exp-id` on `--resume`, and exit codes, confirming `pytest tests/agents/test_run_evolution_cli.py` passes.

## 7. Cross-Cutting Contract, Quality & Packaging Verification

- [x] 7.1 Verify zero production imports of `bookalpha.testing`, verify `hatchling` wheel packaging includes `bookalpha/agents/prompts/v1/*.md`, and run `ruff check .`, `mypy`, `python -m pytest -ra`, and `git diff --check`; confirm all checks pass cleanly with `docs/design.md`, `README.md`, `pyproject.toml`, `src/bookalpha/config.py`, and `src/bookalpha/schemas/` untouched.

## Workflow follow-up

- Review the generated OpenSpec artifacts (`proposal.md`, `design.md`, `specs/*/spec.md`, `tasks.md`) and start implementation via the apply workflow when ready.
- Archive the change after M4 implementation and verification are complete.
