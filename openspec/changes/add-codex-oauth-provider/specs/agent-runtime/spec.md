# Spec Delta

## MODIFIED Requirements

### Requirement: Lazy-loaded role-routed LLM client
The runtime SHALL construct a role-specific client from `LLMConfig`. By default the client MUST use the OpenAI-compatible provider with the configured environment variable names for base URL and API key. An explicit local Codex OAuth configuration MUST select the built-in Codex provider authenticated with ChatGPT instead. The runtime MUST defer importing optional agent transport dependencies until runtime invocation rather than module import.

#### Scenario: Importing runtime modules without optional agent extras
- **WHEN** a caller imports `bookalpha.utils.llm`, `bookalpha.utils.usage`, `bookalpha.utils.diff`, `bookalpha.utils.logging`, or `bookalpha.agents.prompts`
- **THEN** the imports succeed without loading `openai`, `httpx`, `tenacity`, `langgraph`, or `langchain_core`

#### Scenario: Missing credentials fail explicitly
- **WHEN** a caller creates an OpenAI-compatible client for a configured role while the configured API key environment variable is unset or empty
- **THEN** client creation raises an explicit configuration error naming the missing environment variable instead of falling back to mock output

#### Scenario: Unknown role rejected
- **WHEN** a caller requests an LLM client for a role name not defined in `LLMConfig.roles`
- **THEN** client creation raises a `ValueError` listing the supported roles

#### Scenario: Explicit Codex selection does not route into API billing
- **WHEN** a local evolution run selects Codex OAuth and API credentials are also present
- **THEN** its online role requests use only ChatGPT-authenticated Codex, even on auth failure, quota exhaustion, or model errors
- **AND** the LLM API credentials and endpoint are not passed to Codex

## ADDED Requirements

### Requirement: Local Codex authorization lifecycle
BookAlpha SHALL provide a local CLI path for login, status and logout using a dedicated Codex credential store. The official client SHALL own authorization and refresh. BookAlpha MUST NOT read credential files or browser sessions, record tokens, forward tokens to another provider, or act as a website identity relying party.

#### Scenario: Authorize and run a local experiment
- **WHEN** an operator completes the official interactive login and runs evolution with Codex OAuth selected
- **THEN** status can report a ChatGPT session without exposing its details or sending an inference request
- **AND** online role calls return model text or structured output through the configured Codex provider

#### Scenario: No usable authorization
- **WHEN** a Codex session is missing, uses the wrong auth mode, or is rejected after Codex manages refresh
- **THEN** status or the model call fails with instructions to log in again, without starting a browser implicitly or switching providers

#### Scenario: Operator cancels or receives a login failure
- **WHEN** interactive authorization is cancelled or fails
- **THEN** the command exits unsuccessfully with a safe retry message and does not report success or invoke a model

### Requirement: Codex turns cannot operate on the host or the holdout
The Codex transport SHALL be text-only with no Codex execution environment, network tools, connectors, or external tool approvals. Any allowed retrieval SHALL be mediated by the existing bounded BookAlpha tool loop. Generated code SHALL remain plain model output until the existing sandbox explicitly evaluates it.

#### Scenario: Unexpected tool or approval request
- **WHEN** the Codex client requests local execution, external tooling, or user approval
- **THEN** BookAlpha rejects the request and terminates the turn without invoking the action

#### Scenario: Approved BookAlpha retrieval
- **WHEN** a role requests an allowed BookAlpha retrieval tool with the bounded loop enabled
- **THEN** only its existing registered handler can run within the same limits as the legacy role client
- **AND** Codex does not receive direct access to the repository, corpus, or sealed Test provider

#### Scenario: Shared Web demo is configured with the Codex provider
- **WHEN** the Web demo is pointed at a Codex OAuth experiment config
- **THEN** it explains that this mode is local CLI only and does not consume the operator's Codex session or use an API key as fallback
