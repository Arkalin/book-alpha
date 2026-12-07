# project-scaffold Specification

## Purpose

Defines the installable Python package boundaries, runtime version constraints, modular optional dependency groups, entry-point stubs, and smoke verification behavior for the BookAlpha repository skeleton so parallel modules can be developed without heavy upfront dependencies.

## Requirements

### Requirement: Python runtime version constraint
The package metadata SHALL restrict supported Python interpreters to versions `>=3.11,<3.12`, and the repository root MUST pin default toolchain selection to Python `3.11` via `.python-version`.

#### Scenario: Compatible Python 3.11 installation
- **WHEN** a developer installs the package in editable mode under Python `3.11` using `uv` or `pip`
- **THEN** metadata resolution succeeds without interpreter version errors

#### Scenario: Unsupported Python version rejected
- **WHEN** a developer attempts to install the package under Python `3.10`, `3.12`, or `3.13`
- **THEN** the package installer rejects the environment due to `requires-python` incompatibility

### Requirement: Modular optional dependency groups
The package SHALL keep core dependencies limited to lightweight numerical, configuration, and validation libraries, and MUST expose heavy domain dependencies only via standard `[project.optional-dependencies]` groups (`agents`, `rag`, `backtest`, `backend`, `parse`, `report`, `dev`, `all`) compatible with both `uv` and `pip`.

#### Scenario: Minimal core and dev installation
- **WHEN** a developer runs `pip install -e ".[dev]"` or `uv sync --extra dev`
- **THEN** the environment installs without requiring `pyqlib`, `faiss-cpu`, `langgraph`, `fastapi`, or PDF OCR parsers

#### Scenario: Clean package import without optional extras
- **WHEN** only core dependencies are installed and a caller imports `bookalpha` and any of its subpackages
- **THEN** all subpackage imports succeed without raising `ModuleNotFoundError` for optional dependencies

### Requirement: Lockfile deferral and environment template
The repository SHALL provide a `.env.example` template listing required API endpoint and key environment variables without real secrets, and MUST ignore `uv.lock` via `.gitignore` during the skeleton phase.

#### Scenario: Environment template completeness
- **WHEN** a developer inspects `.env.example`
- **THEN** it defines placeholder keys for `LLM_BASE_URL`, `LLM_API_KEY`, `EMBED_BASE_URL`, `EMBED_API_KEY`, `RERANK_BASE_URL`, and `RERANK_API_KEY` with no live credentials

#### Scenario: Local lockfile untracked by git
- **WHEN** `uv` generates a `uv.lock` file in the repository root
- **THEN** `git status` does not report `uv.lock` as an untracked file

### Requirement: Module interface stubs fail explicitly
The repository SHALL organize domain packages under `src/bookalpha/` (`data`, `rag`, `sandbox`, `diagnostics`, `agents`, `backtest`, `utils`) whose unimplemented stub functions MUST raise `NotImplementedError` rather than silently returning dummy values.

#### Scenario: Calling an unimplemented domain stub
- **WHEN** a caller invokes a placeholder function in a domain subpackage before that module is implemented
- **THEN** the function raises `NotImplementedError` with a descriptive message

### Requirement: CLI script stubs expose documented arguments
The repository SHALL provide six runnable CLI scripts under `scripts/` (`prepare_data.py`, `ingest_books.py`, `run_evolution.py`, `run_ablations.py`, `evaluate_test.py`, `export_report.py`) that accept the documented flags and exit cleanly on `--help`.

#### Scenario: Requesting help text from each CLI script
- **WHEN** a user runs `python scripts/<name>.py --help` for any of the six scripts
- **THEN** the process exits with code `0` and prints usage instructions matching the documented flags

#### Scenario: Executing an unimplemented CLI script
- **WHEN** a user runs a skeleton CLI script without `--help` using valid flag syntax
- **THEN** the process exits with a non-zero status and reports that the command is not yet implemented

### Requirement: Minimal backend service stub and frontend placeholder
The repository SHALL provide a minimal HTTP service entry point at `backend/app/main.py` behind the `backend` optional extra and a lightweight `frontend/README.md` placeholder without Node package initialization.

#### Scenario: Backend health endpoint responds
- **WHEN** the `backend` extra is installed and a client sends `GET /health` to the app
- **THEN** the server responds with HTTP `200` and a JSON status payload

#### Scenario: Unimplemented backend API routes report 501
- **WHEN** a client calls any of the six documented experiment, RAG coverage, or demo REST/SSE endpoints
- **THEN** the server responds with HTTP `501 Not Implemented`

#### Scenario: Frontend directory stays Node-free
- **WHEN** a developer inspects `frontend/` in the skeleton
- **THEN** `frontend/README.md` exists describing planned M5 setup and no `package.json` or `node_modules/` is committed
