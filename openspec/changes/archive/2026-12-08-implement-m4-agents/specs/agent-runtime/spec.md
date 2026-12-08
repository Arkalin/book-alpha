# agent-runtime Specification

## Purpose

Defines the role-routed OpenAI-compatible LLM invocation runtime, bounded ReAct tool loop, structured Pydantic output extraction, token usage accounting, unified code diffing, logging setup, and versioned prompt template loading for BookAlpha agents without eager heavy-dependency imports.

## ADDED Requirements

### Requirement: Lazy-loaded role-routed LLM client
The runtime SHALL construct a role-specific OpenAI-compatible client from `LLMConfig` using the configured environment variable names for base URL and API key, and MUST defer importing optional agent transport dependencies until runtime invocation rather than module import.

#### Scenario: Importing runtime modules without optional agent extras
- **WHEN** a caller imports `bookalpha.utils.llm`, `bookalpha.utils.usage`, `bookalpha.utils.diff`, `bookalpha.utils.logging`, or `bookalpha.agents.prompts`
- **THEN** the imports succeed without loading `openai`, `httpx`, `tenacity`, `langgraph`, or `langchain_core`

#### Scenario: Missing credentials fail explicitly
- **WHEN** a caller creates a live LLM client for a configured role while the configured API key environment variable is unset or empty
- **THEN** client creation raises an explicit configuration error naming the missing environment variable instead of falling back to mock output

#### Scenario: Unknown role rejected
- **WHEN** a caller requests an LLM client for a role name not defined in `LLMConfig.roles`
- **THEN** client creation raises a `ValueError` listing the supported roles

### Requirement: Retried LLM calls with bounded tool calling and schema validation
The LLM client SHALL retry transient API failures with exponential backoff up to the role's configured `max_retries`, support a bounded multi-turn tool-calling loop, and parse structured JSON responses into target Pydantic models with schema-error self-correction retries.

#### Scenario: Transient API failure recovers on retry
- **WHEN** an OpenAI-compatible completion request fails with a transient rate-limit, timeout, or 5xx error and succeeds on a subsequent attempt within `max_retries`
- **THEN** the client returns the parsed response and reports the exact retry count to usage tracking

#### Scenario: Bounded ReAct tool loop executes registered tools and terminates
- **WHEN** the model emits one or more tool calls during a ReAct turn
- **THEN** the runtime executes the requested tools, appends serialized tool results to the message history, and caps total tool rounds at the configured bound before requesting a final structured response

#### Scenario: Malformed JSON or schema mismatch triggers correction retry
- **WHEN** a structured completion returns invalid JSON or fails Pydantic validation (for example, fenced markdown JSON or missing required fields)
- **THEN** the runtime extracts valid JSON when possible and otherwise sends the validation error back to the model for bounded correction before failing explicitly

### Requirement: Exact token, request, and retry accounting without built-in pricing tables
Usage accounting SHALL accumulate per-role and total `requests`, `retries`, `input_tokens`, and `output_tokens` into `UsageSummary`, accumulate `estimated_cost_usd` only from explicitly supplied values (defaulting to `0.0`), and persist validated JSON to disk.

#### Scenario: Recording multiple calls across roles
- **WHEN** `record_role_usage` is called repeatedly for different roles and models with token and retry counts
- **THEN** `UsageSummary.roles[role]` and all aggregate totals (`total_requests`, `total_retries`, `total_input_tokens`, `total_output_tokens`, `total_estimated_cost_usd`) equal the exact sums across calls

#### Scenario: Saving and reloading usage summary
- **WHEN** `save_usage_summary` writes a `UsageSummary` to `usage.json`
- **THEN** the written file round-trips cleanly via `UsageSummary.model_validate_json` and preserves zero default cost when no cost override was supplied

### Requirement: Unified code diff and structured logging utilities
The runtime SHALL provide unified line-by-line code diff generation between parent and candidate factor implementations and a logging configurator supporting configurable log levels and optional file output.

#### Scenario: Computing unified diff between parent and candidate code
- **WHEN** `compute_code_diff` is called with two differing factor code strings
- **THEN** it returns standard unified diff text containing `fromfile`/`tofile` headers and changed hunks, and returns an empty string when both inputs are identical

#### Scenario: Configuring console and file logging
- **WHEN** `configure_logging` is called with a log level and an optional `log_file` path
- **THEN** the `bookalpha` logger emits records at or above that level to stderr and creates parent directories to write log records to `log_file`

### Requirement: Versioned external markdown prompt templates
Prompt retrieval SHALL load versioned role templates from external markdown files under `bookalpha.agents.prompts` (`v1/{researcher,critic,coder,diagnostician}.md`) written in Chinese instructions with English schema, operator, and enum identifiers.

#### Scenario: Loading each supported v1 role prompt
- **WHEN** `get_role_prompt(role, version="v1")` is called for `researcher`, `critic`, `coder`, or `diagnostician`
- **THEN** it returns a non-empty prompt template containing role instructions, allowed field/operator constraints where applicable, and strict schema field names

#### Scenario: Rejecting unknown role or version
- **WHEN** `get_role_prompt` is called with an unsupported role name or an unknown prompt version
- **THEN** it raises a `ValueError` identifying the invalid role or version
