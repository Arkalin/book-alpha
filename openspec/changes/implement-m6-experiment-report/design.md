## Context
M4 exposes run_evolution_loop(config, exp_id, resume). M1 exposes evaluate_test.py for frozen runs. Both are placeholders at this baseline. M6 consumes v1 without importing testing code.

## Goals / Non-Goals
Deliver a reproducible matrix and offline reporting. Market data preparation, search, and portfolio fitting remain with their producers.

## Decisions
- Use a dedicated matrix directory with the four config stems as experiment IDs. Validate all four configurations and existing snapshots before dispatch. A separate explicit evaluation command checks all four completed checkpoints before calling M1.
- Read completed runs and distinguish mock-only preview from empirical mode. The evaluated denominator is the manifest counter, reconciled against diagnosed nodes. Candidate share includes pre-evaluation failures. For derivations report both generated and evaluated counts. Report Valid RankIC per diagnosed factor. Node-level Test RankIC is unavailable in v1.
- Export all supplied PeriodMetrics, including baseline, robustness, and upstream named subperiods. For fixed 2024 stress windows compute observed trading-day excess and turnover directly; identify observation count. Preserve individual novelty observations and rejection frequencies. Build economic case descriptions from persisted lineage and mechanism fields.
- Write each report bundle to a new output directory after validation. Keep plotting optional. Use editable Markdown slides with an optional Pandoc PowerPoint conversion.

## Risks / Trade-offs
Real Test/CSI500 and significance values depend on M1 artifacts. Synthetic or missing evidence cannot support a performance conclusion. Report actual sample sizes and empty cells explicitly.
