# Design

## Context

`book-alpha` 当前仅有设计文档（`docs/design.md`）与 `README.md`，目标是在实现任何业务算法前建立可安装、可校验、可并行开发的契约先行骨架（动机与范围详见 `proposal.md`）。本机开发环境中 `uv` 默认可见 Python 3.13，但已本地缓存 Python `3.11.15` 与 `3.10.19`；同时 `pyqlib`、`faiss-cpu`、`mineru`/`docling` 在 macOS arm64 及 Python 3.12+ 上存在编译或二进制轮子兼容风险。

## Goals / Non-Goals

**Goals:**
- 建立严格无环的模块依赖图，使任意模块及 `backend/` 可在不安装/不导入重型可选依赖的前提下引用数据契约与配置模型。
- 保证 5 个分域 YAML 与 4 个 `ablations/*.yaml` 共用单一事实来源（Single Source of Truth），并支持无密钥泄漏的 `config_snapshot.yaml` 导出与往返加载。
- 固化 4 大核心契约、枚举、3 个 RAG ReAct 工具签名、28 个 `quant_ops` 算子签名、6 个 CLI 参数接口及 6 组 FastAPI 路由占位。
- 让 `pytest tests/` 在仅安装 `core + dev`（以及可选 `backend`）的轻量环境下秒级通过。

**Non-Goals:**
- 不设计或实现具体算法细节（Qlib bin 转换流水线、PDF 解析器适配、混合检索打分公式、AST/动态校验规则实现、6 维 IC 向量化计算、LangGraph 节点 prompt 正文、TopkDropout 回测与 BH-FDR/DSR 数学实现）。
- 不在当前阶段固化 `uv.lock` 或引入前端构建工具链。
- 不修改 `docs/design.md` 与 `README.md`（若后续需要同步目录树，在独立文档提交中处理）。

## Decisions

### D1: Python 版本约束与按模块拆分 `optional-dependencies`
- **选择**：`hatchling` 构建后端 + `src/` 布局；`requires-python = ">=3.10,<3.12"` + 根目录 `.python-version`（`3.11`）；`dependencies` 仅包含轻量基础库（`numpy`、`pandas`、`scipy`、`pydantic>=2`、`pyyaml`、`python-dotenv`）；重型库按标准 `[project.optional-dependencies]` 拆分：
  - `agents`: `langgraph`, `langchain-core`, `openai`, `httpx`, `tenacity`
  - `rag`: `faiss-cpu`, `rank-bm25`, `jieba`
  - `backtest`: `pyqlib`, `lightgbm`, `scikit-learn`, `statsmodels`, `shap`
  - `backend`: `fastapi`, `uvicorn[standard]`, `sse-starlette`
  - `parse`: `docling`（`mineru` 可按需单独安装或使用云端 API，避免与主环境 ML 依赖冲突）
  - `report`: `matplotlib`, `seaborn`, `tabulate`
  - `dev`: `pytest`, `pytest-cov`, `ruff`, `mypy`, `types-PyYAML`
  - `all`: 聚合 `agents`、`rag`、`backtest`、`backend`、`report`（刻意排除 `parse`，避免触发重型 OCR/视觉模型下载）
- **理由**：使用 PEP 621 标准 `optional-dependencies` 而非仅 `uv` 私有 `[dependency-groups]`，同时兼容 `uv sync --extra dev` 与 `README.md` 中的 `pip install -e ".[dev]"`。
- **备选方案**：
  - 平铺全量 `dependencies`：骨架期即被迫安装 `pyqlib`/`faiss-cpu`/`docling`，跨平台失败率高，否决。
  - 放宽到 `>=3.10`：Python 3.12/3.13 会在 `M1` 接入 `pyqlib` 时暴露兼容故障，延后返工，否决。

### D2: `includes:` 递归合并 + Pydantic v2（`extra="forbid"`）配置系统
- **选择**：在 `src/bookalpha/config.py` 中实现轻量加载器：
  - 5 个分域 YAML 各自为独立合法文档，供单域加载函数直接读取（如 `load_base_config("configs/base.yaml")`、`load_rag_config("configs/rag.yaml")`）。
  - 4 个 `configs/ablations/*.yaml` 顶层声明相对路径列表 `includes: [../base.yaml, ../llm.yaml, ../rag.yaml, ../evolution.yaml, ../backtest.yaml]`，外加仅包含差异项的字段。
  - 加载器维护已访问规范路径集合 `seen` 检测循环引用；按声明顺序加载被包含文件并将每个分域 YAML 挂入对应顶层 section（或在分域 YAML 内保留单顶层键，如 `base:` / `llm:` / `rag:` / `evolution:` / `backtest:`，使单域加载与合并加载结构完全一致）；随后对字典执行递归深度合并（dict 递归合并，list 与标量直接覆盖）；最后应用 CLI 覆写字典（点分路径或嵌套 dict）并交由 `ExperimentConfig`（`ConfigDict(extra="forbid")`）校验。
  - 跨字段校验器（`@model_validator(mode="after")`）检查：
    1. `train.start_date <= train.end_date < valid.start_date <= valid.end_date < test.start_date <= test.end_date`；
    2. 探索配额 `single_source + cross_synthesis + first_principles == 1.0`（容差 `1e-6`）；
    3. `rag.retrieval.direct_quota + rag.retrieval.proxyable_quota == rag.retrieval.top_k`；
    4. 主标签 `primary_horizon` 包含在 `diagnostic_horizons` 中。
  - 密钥隔离：`llm.yaml` 仅保存 `base_url_env` / `api_key_env` 等环境变量名；导出 `config_snapshot.yaml` 时直接序列化 `ExperimentConfig.model_dump(mode="json")`（不含 `includes` 键），天然不包含任何明文密钥且可原样重载。
- **单域 YAML 顶层结构约定**：每个分域 YAML 使用自身对应的顶层键（例如 `configs/base.yaml` 以 `base:` 开头，或同时由 `load_domain_config` 解包该顶层键），这样 `includes:` 合并多个文件时零键名冲突、结构与 `ExperimentConfig` 及 `config_snapshot.yaml` 1:1 对齐。
- **备选方案**：
  - `hydra-core` / `OmegaConf`：增加框架依赖且默认接管工作目录，与 `README.md` 的 `--config <path>` 约定不符，否决。
  - 消融文件复制全量 YAML：改日期切分或费率需同步改 4–5 处，易造成消融口径漂移，否决。

### D3: 独立零重依赖底层 `src/bookalpha/schemas/`
- **选择**：新增 `src/bookalpha/schemas/` 作为严格叶层（leaf layer），仅依赖 `stdlib` 与 `pydantic>=2`：

```text
  backend/    scripts/
      \         /
       v       v
  [data] [rag] [sandbox] [diagnostics] [agents] [backtest] [utils]
     \     |       |           |          |         |         /
      +----+-------+-----------+----+-----+---------+--------+
                                    v
              +------------------------------------------+
              |  bookalpha/config.py + bookalpha/schemas |
              |  (stdlib + pydantic v2 only; strict DAG) |
              +------------------------------------------+
```

- `schemas/sandbox.py` 中的 `ComputeFactorFn(Protocol)` 使用 `from __future__ import annotations` 与 `if TYPE_CHECKING: import pandas as pd`，确保运行时 `import bookalpha.schemas` 不触发 `pandas` / `numpy` 加载。
- 各业务子包 `__init__.py` 仅做轻量导出或保持极简，严禁在导入期 eager import 任何 optional extra 库。
- **备选方案**：将 `schemas.py` 分散在原 7 个子包下。虽与 `docs/design.md` 目录树 1:1 一致，但 `rag` 依赖 `diagnostics.DecaySymptom` 与 `data.AVAILABLE_FIELDS`，`diagnostics` 依赖 `sandbox.ASTMetrics`，易形成隐式耦合与循环导入，否决。

### D4: 共享目录树与契约明细

```text
book-alpha/
|-- .python-version              # 3.11
|-- .env.example                 # LLM/EMBED/RERANK_* (plus optional MINERU_API_KEY)
|-- .gitignore                   # append uv.lock
|-- pyproject.toml
|-- configs/
|   |-- base.yaml
|   |-- llm.yaml
|   |-- rag.yaml
|   |-- evolution.yaml
|   |-- backtest.yaml
|   `-- ablations/
|       |-- no_rag.yaml
|       |-- no_evolution.yaml
|       |-- no_diagnosis.yaml
|       `-- full.yaml
|-- src/bookalpha/
|   |-- __init__.py              # __version__ = "0.1.0"
|   |-- config.py
|   |-- schemas/
|   |   |-- __init__.py          # re-exports all public contracts & enums
|   |   |-- common.py            # AVAILABLE_FIELDS, AUXILIARY_FIELDS, core enums
|   |   |-- rag.py               # ChunkMetadata, KnowledgeCard, RetrievalResult, ChapterContext
|   |   |-- sandbox.py           # ComputeFactorFn, ASTMetrics, DynamicCheckResult, HealthCheckResult, SandboxReport
|   |   |-- diagnostics.py       # 6D metric models, NoveltyMetrics, FitnessBreakdown, GateResult, DiagnosisReport
|   |   |-- evolution.py         # SourceClaim, CreativeExtension, HypothesisSpec, CriticReview, RevisionPlan,
|   |   |                        # EvolutionNode, ExperienceEntry, ChapterCoverage, EventRecord, UsageSummary
|   |   `-- backtest.py          # SynthesisMode, PeriodMetrics, RobustnessMetrics, BacktestSummary
|   |-- data/                    # __init__.py, loader.py
|   |-- rag/                     # __init__.py, ingest.py, retriever.py, tools.py
|   |-- sandbox/                 # __init__.py, quant_ops.py, ast_checker.py, runner.py
|   |-- diagnostics/             # __init__.py, engine.py
|   |-- agents/                  # __init__.py, graph.py, memory.py, prompts.py
|   |-- backtest/                # __init__.py, synthesis.py, runner.py, stats.py
|   `-- utils/                   # __init__.py, llm.py, usage.py, logging.py, diff.py
|-- scripts/
|   |-- prepare_data.py
|   |-- ingest_books.py
|   |-- run_evolution.py
|   |-- run_ablations.py
|   |-- evaluate_test.py
|   `-- export_report.py
|-- backend/
|   |-- __init__.py
|   `-- app/
|       |-- __init__.py
|       `-- main.py
|-- frontend/
|   `-- README.md
`-- tests/
    |-- conftest.py
    |-- test_config.py
    |-- test_schemas.py
    `-- test_skeleton_smoke.py
```

#### 关键枚举与算子清单一览（严格对齐 `docs/design.md`）
- `AVAILABLE_FIELDS`（13 个）：`open`, `high`, `low`, `close`, `volume`, `vwap`, `amount`, `turnover`, `market_cap`, `industry`, `is_limit_up`, `is_limit_down`, `is_suspended`。
- `AUXILIARY_FIELDS`（不暴露给因子函数）：`is_st`, `next_open_limit_up`, `next_open_limit_down`, `next_open_suspended`。
- `DecaySymptom`（15 个）：`OVERFIT_DROP`, `SIGN_FLIP`, `TEMPORAL_DECAY`, `FAST_HORIZON_DECAY`, `TOO_SLOW_LAG`, `REGIME_SENSITIVE`, `HIGH_VOL_CRASH`, `STYLE_BETA_DRIFT`, `INDUSTRY_CONCENTRATION`, `COST_EROSION`, `ILLIQUID_LIMIT_TRAP`, `OUTLIER_NONLINEAR`, `SHORT_SIDE_ONLY`, `NON_MONOTONIC`, `HIGH_REDUNDANCY`。
- `quant_ops`（28 个）：
  - 时序（18）：`ts_delay`, `ts_delta`, `ts_mean`, `ts_std`, `ts_rank`, `ts_zscore`, `ts_corr`, `ts_cov`, `ts_beta`, `ts_skew`, `ts_kurt`, `ts_decay_linear`, `ts_ema`, `ts_ols_resid`, `ts_max`, `ts_min`, `ts_argmax`, `frac_diff`。
  - 横截面（10）：`cs_rank`, `cs_zscore`, `cs_demean`, `cs_weighted_mean`, `cs_winsorize_mad`, `cs_group_demean`, `cs_group_weighted_mean`, `cs_group_rank`, `cs_neutralize`, `cs_resid`。
- RAG ReAct 工具（3 个）：`search_alpha_ideas`, `search_remediation`, `get_chapter_context`。
- FastAPI 占位路由（`/health` -> `200`，其余 -> `501`）：
  - `GET /api/experiments`
  - `GET /api/experiments/{exp_id}/tree`
  - `GET /api/experiments/{exp_id}/nodes/{node_id}`
  - `GET /api/experiments/{exp_id}/backtest`
  - `GET /api/rag/coverage/{exp_id}`
  - `POST /api/demo/run`、`GET /api/demo/stream/{task_id}`

#### 消融覆盖矩阵（`configs/ablations/*.yaml`）

| 文件 | `ablation_name` | `use_idea_rag` | `use_remediation_rag` | `use_6d_diagnosis` | `max_iter_per_seed` |
| --- | --- | :---: | :---: | :---: | :---: |
| `no_rag.yaml` | `no_rag` | `false` | `false` | `true` | `4` |
| `no_evolution.yaml` | `no_evolution` | `true` | `false` | `false` | `1` |
| `no_diagnosis.yaml` | `no_diagnosis` | `true` | `false` | `false` | `4` |
| `full.yaml` | `full` | `true` | `true` | `true` | `4` |

#### `# DRAFT` 占位初值（正式消融前须冻结）
- `rag.yaml`：`formula_list_downweight: 0.7`、`rrf_k: 60`、`rerank_candidates: 20`、`top_k: 5`（`direct_quota: 3`, `proxyable_quota: 2`）。
- `evolution.yaml`：
  - 探索配额：`single_source: 0.45`, `cross_synthesis: 0.30`, `first_principles: 0.25`（取文档区间中值，和为 `1.0`）。
  - 适应度惩罚：`lambda_decay: 0.30`, `lambda_to: 0.20`, `lambda_cplx: 0.005`, `lambda_corr: 0.50`, `ast_node_baseline: 80`, `epsilon: 1.0e-4`, `corr_penalty_threshold: 0.50`, `resid_icir_weight: 0.50`。
  - 症状判定阈值：在 `evolution.yaml` 的 `symptom_thresholds` 节填入初值并全部标注 `# DRAFT`（如 `overfit_retention_min: 0.50`、`fast_decay_halflife_max: 3.0`、`high_redundancy_corr: 0.70` 等）。
  - 沙箱内存上限：`memory_limit_mb: 2048`（超时 `30s`、覆盖率 `0.70`、截面标准差 `1.0e-8`、动态样本 `30 x 200`、`atol: 1.0e-8` 均直接取自 `docs/design.md`）。

### D5: 后端/前端与锁文件边界
- `backend/` 独立于 `src/bookalpha/`，匹配 `README.md` 中的 `uvicorn backend.app.main:app --reload --port 8000`；`tests/test_skeleton_smoke.py` 对 `backend` 的 HTTP 测试在未安装 `fastapi` 时通过 `pytest.importorskip("fastapi")` 优雅跳过，安装 `backend` extra 时完整校验 `200`/`501`。
- `frontend/` 仅提交 `README.md` 占位，避免在纯 Python 骨架阶段引入 `node_modules`。
- `.gitignore` 追加 `uv.lock`，待 `M1` 集成 `pyqlib` 后再评估是否提交跨平台锁文件。

## Risks / Trade-offs

- **新增 `schemas/` 与 `docs/design.md` 原始 7 子包图示略有差异** -> 在 `openspec` 规范与包内 docstring 中明确说明职责，并在各业务子包 `__init__.py` 按需 re-export；待用户需要时再同步更新 `docs/design.md` 与 `README.md`。
- **Schema 过早过度细化可能在 `M1`–`M4` 落地时产生小幅字段调整** -> 对尚未定型的细粒度嵌套统计保留清晰的可选字段/映射结构，核心 4 大契约顶层字段严格对齐 `docs/design.md`，变更时集中在 `src/bookalpha/schemas/` 单目录评审。
- **`# DRAFT` 初值可能被误当作最终冻结超参直接跑正式消融** -> 在 YAML 中逐项标注 `# DRAFT: freeze before formal ablation`，并在 `ExperimentConfig` 中保留 `config_frozen: false` 显式标记位，方便后续 `run_ablations.py` 与 `evaluate_test.py` 做前置提醒。
- **暂不提交 `uv.lock` 会导致不同成员安装到略有不同的次版本依赖** -> 在 `pyproject.toml` 中为 `core` 依赖设置合理的主版本下限/上限（如 `pydantic>=2.7,<3`），待 `M1` 验证 `pyqlib` 后统一补齐锁文件。
