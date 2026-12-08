# Design

## Context

`scripts/run_evolution.py` loads the experiment configuration and delegates to the evolution graph. The graph gets its role clients from `create_llm_client` via the service factory and uses their shared JSON validation, bounded tool loop and usage callback. The dashboard's live runner separately checks API-key availability before starting its subprocess; its HTTP API does not authenticate an individual operator. Corpus ingestion uses another HTTP adapter.

## Goals / Non-Goals

**Goals:** Keep role routing and ToolSpec handlers provider-independent. A Codex turn must not be able to inspect or modify the research workspace. Keep an experiment's provider selection reproducible without putting account state in experiment configuration.

**Non-Goals:** No identity or session endpoints for the dashboard, account migration, token sharing, generic OpenAI bearer authentication with Codex tokens, or changes to the research data/sandbox pipeline.

## Decisions

1. **Use the official Codex app-server via stdio.** Use the built-in provider, managed ChatGPT login and `account/read` to require the correct account type before any inference. Expose local `login`, `status` and `logout` commands; show the official browser authorization URL to the user and cancel a pending attempt on interrupt. Status is a cached auth check, not proof of current model entitlement. Report a final authorization error as a relogin instruction and do not retry it through another provider. This follows the [app-server account and turn protocol](https://learn.chatgpt.com/docs/app-server) and [Codex credential and refresh behavior](https://learn.chatgpt.com/docs/auth).
2. **Do not inherit another Codex installation's state.** Use an application-specific private directory outside the repo for Codex-managed file credentials, an isolated home and working directory, and a small child-environment allowlist. Never read the auth file or keychain and never pass API key/base URL variables. Start with the built-in provider and ChatGPT-only authentication; do not load arbitrary integrations or project instructions. Distinguish login diagnostics from inference errors without logging raw protocol errors or account metadata.
3. **Only send text and keep retrieval app-owned.** Start ephemeral threads with an empty execution-environment list, approvals forbidden, and shell, web, hooks, connectors, plugins and subagents disabled. Do not register Codex-side tools. When BookAlpha offers a retrieval tool, carry its existing schema in the prompt and interpret a strict JSON tool-call envelope as a request to the existing ToolSpec loop. The adapter does not execute it. Reject unexpected tool/approval protocol messages and terminate the child on failures or timeout. Unlike an ordinary read-only shell, this gives the model no Codex execution environment in which to read protected data.
4. **Select the transport in experiment YAML.** Keep `openai_compatible` and its shipped role models as the unchanged default. An optional overlay selects `codex_oauth` and compatible role model IDs. Do not repurpose `LLM_API_KEY`, an environment credential, or the RAG provider settings as an automatic provider selector. Keep web API-key and offline replay behavior for legacy configs, and make the web demo decline online use of a local Codex configuration. Require the same snapshotted provider on resumption.

## Risks / Trade-offs

- [Codex does not expose equivalent chat temperature/output-token options] Document that these legacy knobs do not constrain Codex and that the role timeout still applies. Keep costs unpriced and account for available token counts without claiming they are monetary or plan-limit measurements.
- [App-server version and account entitlements vary] Verify against the generated protocol from the installed official CLI (0.174.0), document the supported version, and fail without inference if the required isolation and auth settings are unsupported. A completed paid or subscription inference is not part of automatic verification.
- [OAuth account or policy may reject a turn] Keep that error actionable without printing the raw server output. Never fall back to legacy credentials. Codex plan usage may consume the account's allowance or credits according to that account's own settings.
- [Separate process and text tool requests cost more latency than a plain API call] Start with a small bounded adapter. Keep the existing role timeouts and retry decisions and avoid replaying ambiguous requests where the server might already have accepted the turn.

## Migration Plan

No migration for existing users. For Codex, install the supported CLI, log into the dedicated local store, select the overlay and use the normal evolution CLI. To stop using Codex, log out of that store and use a legacy config for a new experiment. Do not change an existing experiment's model provider on resume.
