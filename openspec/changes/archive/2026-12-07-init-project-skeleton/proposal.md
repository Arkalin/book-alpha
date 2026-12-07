# Proposal

## Why

`book-alpha` 目前仅有系统设计文档（`docs/design.md`）与 `README.md`，尚无可安装的 Python 包结构、配置加载机制与跨模块共享的数据契约。依据 `docs/design.md` 第 6 节的 `M1`–`M6` 并行开发规划，需要先建立一个“契约先行”的项目骨架，把打包与依赖分层、分域/消融配置继承、4 大核心数据契约及接口占位固定下来，使后续各模块能够基于统一口径独立开发与 Mock 单测，同时避免 `pyqlib`、`faiss-cpu`、`mineru`/`docling` 等重型依赖在起步阶段阻塞环境安装。

## What Changes

- 初始化 Python 项目打包与工具链配置：`pyproject.toml`（`requires-python = ">=3.10,<3.12"`、轻量 `core` 依赖及按模块拆分的 `[project.optional-dependencies]`，`ruff`/`mypy`/`pytest` 配置）、`.python-version`（`3.11`）与 `.env.example`。
- 在 `.gitignore` 中忽略 `uv.lock`，骨架阶段暂不提交锁文件，待 `M1` 接入 `pyqlib` 等二进制依赖并验证跨平台解析后再决定是否锁定提交。
- 建立 5 个分域 YAML 配置（`configs/{base,llm,rag,evolution,backtest}.yaml`）与 4 个等预算消融配置（`configs/ablations/{no_rag,no_evolution,no_diagnosis,full}.yaml`）；未拍板超参以 `# DRAFT` 注释标注初值；`llm.yaml` 仅保存环境变量名而不存明文密钥。
- 新增 `src/bookalpha/config.py`，实现基于 `includes:` 的轻量递归 dict 合并、CLI 覆写、Pydantic v2（`extra="forbid"`）强校验，以及脱敏的 `config_snapshot.yaml` 导出。
- 新增零重依赖独立底层 `src/bookalpha/schemas/`（`common`、`rag`、`sandbox`、`diagnostics`、`evolution`、`backtest`），冻结 4 大核心契约（`ChunkMetadata`/`KnowledgeCard`、`compute_factor`、`DiagnosisReport`、`EvolutionNode`）与公共枚举，确保依赖图为严格 DAG。
- 在 `src/bookalpha/` 下建立 7 个业务子包（`data`、`rag`、`sandbox`、`diagnostics`、`agents`、`backtest`、`utils`）的最小接口 stub（`NotImplementedError`），完整声明 3 个 RAG ReAct 工具签名与 `quant_ops` 28 个向量化算子签名。
- 建立 `scripts/` 下 6 个 CLI 入口 stub（`prepare_data.py`、`ingest_books.py`、`run_evolution.py`、`run_ablations.py`、`evaluate_test.py`、`export_report.py`），参数与 `README.md` 对齐且支持 `--help`。
- 建立 `backend/app/main.py` 最小 FastAPI 路由 stub（`GET /health` 返回 `200`，6 组 REST/SSE 路由返回 `501 Not Implemented`，归入 `backend` extra）。
- 建立 `frontend/README.md` 目录占位说明，不在此阶段初始化 Vite/React/Node 依赖树。
- 新增 `tests/` 冒烟与契约单测（`test_config.py`、`test_schemas.py`、`test_skeleton_smoke.py`），验证无重依赖导入、配置加载/合并/校验/脱敏快照、Schema JSON 往返与 CLI `--help`。

**Non-Goals / 范围外**
- 不实现任何业务算法（数据下载与 Qlib bin 转换、PDF 解析与索引检索、AST/动态沙箱校验逻辑、6 维 IC 计算、LangGraph 状态机执行、Qlib 回测引擎、SSE 实际流式推送）。
- 不初始化 `frontend/` 的 `package.json` 或安装 `node_modules`（留待 `M5` 变更）。
- 不修改现有 `docs/design.md` 与 `README.md`。

## Capabilities

### New Capabilities
- `project-scaffold`: Python 包结构、版本约束（`>=3.10,<3.12`）、按模块拆分的 `optional-dependencies`、业务子包/CLI/FastAPI 最小占位、`frontend/` 占位及轻量冒烟验收契约。
- `experiment-config`: 分域 YAML 配置与 `ablations/` `includes:` 继承合并、CLI 覆写、Pydantic v2 严格校验（`extra="forbid"`）以及无明文密钥的 `config_snapshot.yaml` 持久化能力。
- `core-contracts`: 零重依赖 `src/bookalpha/schemas/` 独立底层、4 大核心数据契约与共享枚举定义，以及核心跨模块函数/Protocol 签名规范。

### Modified Capabilities
（无；当前仓库尚无已归档的 durable specs。）

## Impact

- **新增文件**：`pyproject.toml`、`.python-version`、`.env.example`、`configs/**/*.yaml`、`src/bookalpha/**`、`scripts/*.py`、`backend/app/main.py`、`frontend/README.md`、`tests/*.py`。
- **修改文件**：`.gitignore`（补充忽略 `uv.lock`）。
- **外部依赖**：`core` 仅引入轻量基础包（`numpy`、`pandas`、`scipy`、`pydantic>=2`、`pyyaml`、`python-dotenv`）；重型依赖（`langgraph`、`openai`、`faiss-cpu`、`pyqlib`、`lightgbm`、`fastapi`、`docling`/`mineru` 等）全部隔离在 `[project.optional-dependencies]` 中，同时兼容 `uv` 与 `pip install -e ".[dev]"`。
- **未改动文件**：`docs/design.md`、`README.md`、`openspec/config.yaml`。
