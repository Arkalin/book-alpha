# Tasks

## 1. Codex compatibility and lifecycle

- [x] 1.1 Build and test a private stdio app-server launcher with an isolated Codex home and child environment, bounded I/O and deterministic cleanup. Check the supported CLI's generated schema and unauthenticated handshake in a temporary home, without sending an inference turn.
- [x] 1.2 Add local login, status and logout commands using managed ChatGPT auth. Verify successful login, missing or wrong-mode authorization, logout/relogin, cancellation and failed login against a subprocess fake. Confirm that status and login do not make model calls.

## 2. Local research model routing

- [x] 2.1 Connect the opt-in provider to the role client via an experiment overlay, preserving configured default API-key routing, old snapshots and resume matching. Test config and legacy credential handling with temporary config and fake endpoints or clients only.
- [x] 2.2 Implement ephemeral, environment-free text turns. Preserve structured responses, usage and app-owned bounded ToolSpec retrieval; fail closed on auth errors, unexpected RPCs, malformed protocol or expiry. Verify these with a fake app-server, including that it inherits no ordinary credentials or repository working directory.
- [x] 2.3 Fail explicitly for shared Web live mode using Codex while retaining legacy live/offline routing. Add a Web availability regression test and a short README path for install, login, status, safe retry and use of the opt-in config; verify the documented auth commands' help.

## 3. User-entry verification

- [x] 3.1 Use a temporary experiment config and fake model/infrastructure from the actual evolution CLI through to the provider until a usable model response; also exercise missing/expired auth, cancelled or failed login and old API-key/config paths. Run the impacted existing unit/contract checks, document their results and list the manual real-account check. Do not access real credentials, production endpoints or sealed Test data.

## Verification

- `python -m pytest tests/integration/test_codex_oauth.py`: 2 passed. The real CLI finished synthetic one-budget experiments via the stdio fake and the loopback HTTP legacy endpoint. Missing and expired auth made no HTTP fallback request; no holdout provider was built.
- `python -m pytest tests/utils/test_codex.py`: 18 passed, covering login cancellation/failure, text/structured output, bounded retrieval, usage and fail-closed errors. `python -m pytest tests/web/test_demo_sse.py tests/agents/test_run_evolution_cli.py`: 28 passed. `python scripts/codex_auth.py --help` listed login, status and logout.
- `python -m pytest -ra` with a clean environment, temporary home and `PYTHON_DOTENV_DISABLED=1`: 877 passed, 2 platform/tool skips and 2 failures limited to tests that intentionally load their own generated `.env`. Both passed in isolation with `python -m pytest tests/analysis/test_matrix.py -k test_batch_budget_from_config_and_env_at_dispatch` and no dotenv-disable variable.
- `ruff check .`, `mypy`, `git diff --check` and `openspec validate add-codex-oauth-provider --strict` passed. The official macOS CLI 0.174.0 accepted the isolated profile, reported no account and confirmed restrictive feature/thread settings; no inference turn was sent.
- Manual acceptance remains: sign in with an authorized user's own account and confirm a response from an entitled model using a disposable Train/Valid experiment. This checks browser consent, live entitlement/usage and managed refresh for that account, which the offline tests cannot verify. Do not use sealed Test data.
