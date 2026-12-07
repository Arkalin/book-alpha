# AGENTS.md

## Git Commit Conventions

- Create a commit only when the user explicitly asks for one. Keep each commit to one logical change. Stage only the relevant files or hunks and leave unrelated edits untouched.
- Format the subject as `type(scope): summary`, or `type: summary` when no scope is needed. Use lowercase for `type` and `scope`. Start the summary with an English verb in the imperative mood, describe what changed, and omit the final period.
- Types: `feat` for new functionality, `fix` for bug fixes, `docs` for documentation or OpenSpec planning, `refactor` for restructuring without behavior changes, `perf` for performance improvements, `test` for tests, `style` for formatting only, `build` for build or dependency changes, `ci` for continuous integration, `chore` for other maintenance, and `revert` for reversions.
- Use the affected module as the scope, such as `data`, `rag`, `diagnostics`, `backtest`, or `openspec`. When motivation, impact, or migration steps need explanation, add a body after a blank line. For breaking changes, use `type(scope)!: summary` (or `type!: summary` without a scope) and add a `BREAKING CHANGE:` footer describing the impact and how to migrate.
- Before committing, run checks relevant to the change. Use `git diff --cached --check` to check whitespace and `git diff --cached` to review the staged changes. Keep unrelated edits, real secrets, raw market data, and local experiment artifacts out of the commit.

Examples:

```text
feat(diagnostics): add turnover cost analysis
fix(data): prevent label leakage across splits
docs(openspec): propose the project skeleton
```
