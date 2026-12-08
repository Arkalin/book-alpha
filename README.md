# BookAlpha

> 基于**量化研究书籍双库 RAG** 与 **6 维 IC 衰减诊断**的自主因子进化系统（AutoResearch）

## 项目简介

`BookAlpha` 旨在构建一个可解释、可追溯、抗过拟合的自主 Alpha 因子研发闭环：

```text
提出因子猜想 (Researcher + 灵感库 RAG / 自主探索配额)
   → 蓝军两层解耦审查 (Critic: 锚点忠实度 + 推演反照抄 / 常识 / 防窥探)
   → 生成受限 Python 因子代码 (Coder + quant_ops)
   → 子进程沙箱与双层防未来函数校验 (AST 静态 + 截断动态扰动)
   → 6 维定量 IC 衰减诊断 (时序 / 周期 / Regime / 风格残差 / 换手成本 / 分布不对称)
   → 检索书本修正理论或互补灵感 (Diagnostician + 方法论库/灵感库 RAG)
   → 修正因子代码或劣变回滚 (Keep-or-Revert 进化树)
```

### 核心特点
- **双库书籍 RAG（灵感优先、溯源解耦）**：将经典量化教材与论文拆分为**因子灵感库（`alpha_idea`）**与**衰减修正方法论库（`remediation`）**且支持跨库按需互通；离线采用公式级 Markdown + LaTeX 解析并蒸馏**机制优先（去公式化）卡片**以降低公式锚定；检索采用 `FAISS + BM25 + Rerank` 混合检索，以**三档可迁移性软标注（`direct / proxyable / non_transferable`）+ 配额混排**替代字段硬过滤（保留可构造日频代理变量的跨源灵感），按 `decay_symptom` 症状路由；输出显式拆分**原书灵感锚点（`source_claim`）**与**自主推演（`creative_extension`）**。
- **双层防未来函数与严防泄漏**：
  - 数据层对 `Train / Valid / Test` 实施物理隔离，**`Test` 集（2024–2025+）在进化阶段全程封存**，并预留收益标签边界缓冲。
  - 沙箱层采用 **AST 静态检查** + **截断扰动动态一致性测试**，拦截隐蔽前视偏差。
- **确定性 6 维 IC 衰减诊断**：拒绝仅把裸 `IC / Sharpe` 丢回给 LLM 盲改，而是计算时序衰减、$T+1\sim 20$ 周期半衰期、市场状态（Regime）分域、行业/风格正交化残差 IC、换手与成本侵蚀、分布与多空不对称 6 维画像，并检测池内最大相关性及与 `Alpha158` 的最大相关性（`max_corr_alpha158`，用于原创度监控）。
- **多角色协作与带回滚进化树**：基于 `LangGraph` 编排 4 个角色（`Researcher` / 两层解耦蓝军 `Critic` / `Coder` / `Diagnostician`），按探索配额混合**单源改写/代理迁移、跨章杂交与无锚自主原创**；Critic 仅对 `source_claim` 核查忠实度、对 `creative_extension` 鼓励创新并反 1:1 照抄；维护带 `Keep-or-Revert` 回滚机制的进化树、失败经验记忆库与软性章节覆盖度提示，完整保留并展示失败/淘汰分支。
- **严谨 Qlib 实盘验证**：统一 5 日远期开盘收益标签（`Ref($open, -6)/Ref($open, -1) - 1`），接入 Qlib `TopkDropoutStrategy`（含 A 股佣金、印花税、滑点、涨跌停与 T+1 限制），按**等权/滚动 ICIR、LightGBM、`Alpha158` 增量叠加**三口径齐报，并做 `CSI300 → CSI500` 跨池泛化与多重检验校正（BH-FDR / DSR）。
- **交互式可视化看板**：`FastAPI + React/Vite` Web 应用，默认离线读取 `runs/<exp_id>/` 回放实验轨迹、进化树、书籍原文引用、代码 `diff` 与 6 维衰减图，并提供轻量单因子 SSE 实时进化演示入口。

---

## 系统架构

```mermaid
flowchart LR
    Books["量化书籍 / 论文"] --> RAG["双库 RAG (灵感库 + 方法论库)"]
    Market["A 股日频行情 + 行业 + 市值"] --> Data["Qlib Bin (Train / Valid | Test 隔离)"]
    RAG <--> Agents["LangGraph 4角色 + 进化树记忆"]
    Agents --> Sandbox["受限 Python 沙箱 + 双层防未来函数"]
    Sandbox --> Diag["6 维 IC 衰减诊断引擎"]
    Diag --> Agents
    Agents --> Pool["入池因子库"]
    Pool --> Qlib["Qlib 三口径实盘回测 (TopkDropout)"]
    Data --> Qlib
    Qlib --> Runs["runs/exp_id 离线轨迹与净值"]
    Runs --> Web["FastAPI + React/Vite 看板"]
```

---

## 规划目录结构

```text
book-alpha/
├── README.md                     # 本文件：环境、数据、建库与复现说明
├── docs/
│   └── design.md                 # 系统架构与接口设计规范
├── pyproject.toml                # Python 依赖配置（uv / pip）
├── .env.example                  # API Key 环境变量模板（勿提交真实密钥）
├── .gitignore                    # 忽略原始书籍 PDF、行情数据、向量索引与大体积运行产物
├── configs/
│   ├── base.yaml                 # 数据路径、日期切分、主标签、随机种子
│   ├── llm.yaml                  # OpenAI 兼容端点与按角色模型路由
│   ├── rag.yaml                  # 切片、双库配置、Embedding/Rerank、软标注混排配额
│   ├── evolution.yaml            # 探索配额、适应度权重、入池门控、评估预算 B、最大轮数
│   ├── backtest.yaml             # Qlib TopkDropout、费率、印花税、涨跌停规则
│   └── ablations/                # no_rag / no_evolution / no_diagnosis / full
├── src/bookalpha/
│   ├── data/                     # 数据加载、动态成分股、行业市值对齐、Test 隔离锁
│   ├── rag/                      # PDF 公式解析、切片/卡片蒸馏、混合检索与 ReAct 工具
│   ├── sandbox/                  # quant_ops 向量化算子、AST 检查、动态截断校验、子进程沙箱
│   ├── diagnostics/              # 6 维 IC 衰减诊断、症状标签分类、适应度与入池门控
│   ├── agents/                   # LangGraph 状态图、4 角色 Prompt/Schema、进化树与记忆
│   ├── backtest/                 # Qlib 封装、三口径合成、TopkDropout、BH-FDR/DSR 统计
│   └── utils/                    # LLM 路由、Token/费用统计、日志与代码 diff 工具
├── scripts/
│   ├── prepare_data.py           # 下载与构建 A 股 Qlib bin 数据集
│   ├── ingest_books.py           # 从 EPUB、PDF 或 Markdown 构建双库检索索引
│   ├── run_evolution.py          # 运行单组 AutoResearch 进化（支持 --resume）
│   ├── run_ablations.py          # 批量运行 4 组等预算消融实验
│   ├── evaluate_test.py          # 封存 Test 集一次性评估（含 CSI500 跨池迁移）
│   └── export_report.py          # 导出报告用 Markdown/LaTeX 表格与图表
├── backend/                      # FastAPI 后端（REST + SSE）
├── frontend/                     # React + Vite + TypeScript 前端看板
└── tests/                        # 单元测试（防未来函数、沙箱隔离、时间锁、RAG 软过滤混排）
```

---

## 环境配置

> [设计对照与验证边界](docs/integration-review.md)记录 M1–M6 的交接方式。只看离线示例不需要 API、Qlib、书籍或真实行情；[示例实验](tests/fixtures/runs/demo/)只含合成数据。开发时可参考[模块分工与替身指南](docs/parallel-development.md)。

- **Python**：仅支持 3.11.x
- **Node.js**：22.18+（看板与其测试）
- **硬件要求**：普通笔记本 CPU 即可完成回测与实验（LLM 默认使用 OpenAI 兼容 API；Embedding、Rerank 和 PDF 解析各用独立配置）

```bash
# 1. 创建虚拟环境并安装 Python 依赖
python3.11 -m venv .venv        # Windows: py -3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 2. 离线验证；生成 runs/demo/，已有同名目录时请更换 --exp-id
python -m pytest tests/contracts tests/test_mock_pipeline.py
python -m bookalpha.testing.demo --exp-id demo

# 3. 仅接入真实外部服务时配置 API Key
cp .env.example .env
# 需配置项：
#   LLM_BASE_URL=...
#   LLM_API_KEY=...
#   EMBED_BASE_URL=...
#   EMBED_API_KEY=...
#   RERANK_API_KEY=...

# 4. 运行真实研究链路和 Web API 所需的可选依赖
pip install -e ".[dev,all]"          # 解析本地 PDF 可另装 .[parse]
npm ci --prefix frontend
```

### 可选：用自己的 Codex 授权运行本机实验

在 macOS 或 Linux 安装[官方 Codex CLI](https://learn.chatgpt.com/docs/cli) 的独立可执行文件并放入 `PATH`，确认 `codex --version` 为 `codex-cli 0.174.0`。安装 BookAlpha 后，在仓库根目录运行：

```bash
python scripts/codex_auth.py login       # 打开终端给出的 OpenAI 链接；Ctrl+C 可取消
python scripts/codex_auth.py status      # 检查本地登录状态，不调用模型
python scripts/run_evolution.py --config configs/codex-oauth.yaml --budget 1
```

先按下文准备 Train/Valid 数据和 RAG 索引；Embedding、Rerank 和离线语料处理仍用各自原有配置。此示例给在线角色选择 `gpt-6.2-sol`，如账户不支持，请在配置副本中替换为该账户可用的模型。Codex 使用账户自身的计划额度或已配置的 credits；不回退到 `LLM_API_KEY`，也不使用快速档。现有 `temperature` 和 `max_tokens` 不约束 Codex，角色超时仍生效。

授权失效时重新运行 `python scripts/codex_auth.py login`；需要切换账号可先执行 `python scripts/codex_auth.py logout`。授权由 Codex 保存在 `~/.bookalpha/codex-oauth/profile`，与普通 Codex 登录独立；可用 `BOOKALPHA_CODEX_STATE_DIR` 指定仓库外的专用私有目录。不要复制或分享该目录。此选项仅用于本机 CLI；Web 演示不会使用本机会话，普通配置仍走原有 API Key 路径。

---

## 数据与语料准备

> **版权与合规声明**：本仓库**仅提交代码与建库脚本**，不包含任何受版权保护的书籍 PDF、预构建商业语料索引或原始行情数据文件。请按以下说明自行准备本地数据与书目。

### 1. A 股市场数据
- **股票池**：主实验 `CSI300`（沪深 300），跨池泛化 `CSI500`（中证 500），均采用**历史动态成分股**（避免幸存者偏差）。
- **时间切分**：
  - `Train`：`2016-01-01` – `2020-12-31`
  - `Valid`：`2021-01-01` – `2023-12-31`（进化闭环唯一可见反馈区，末端预留标签缓冲）
  - `Test`：`2024-01-01` – `2025-12-31`（或最新可用交易日，全程物理隔离封存）
- **数据字段**：日频 `open, high, low, close, volume, vwap, amount` + `turnover`（换手率）+ `market_cap`（流通市值）+ `industry`（申万一级行业），以及严格因果（$\le t$ 日）可读的历史交易状态特征 `is_limit_up, is_limit_down, is_suspended`；回测层另使用 $t+1$ 日撮合状态与 `is_st` 进行交易过滤。
- **推荐来源**：Qlib 社区更新数据包（如 `chenditc/investment_data`）配合 `Baostock / AkShare / Tushare` 补齐行业与市值。

```bash
python scripts/prepare_data.py --config configs/base.yaml --evolution-only
```

### 2. RAG 书籍与论文语料清单
将合法获取的 EPUB、PDF 或 Markdown 分别放入 `data/raw_books/alpha_idea/` 与 `data/raw_books/remediation/`。EPUB 无需先转 Markdown，可与其他格式混用。

- **因子灵感库（`alpha_idea`）**
  - Igor Tulchinsky, *Finding Alphas: A Quantitative Approach to Building Trading Strategies*
  - Zura Kakushadze & Juan Andrés Serur, *151 Trading Strategies*（含公开 arXiv 预印本）
  - Zura Kakushadze, *101 Formulaic Alphas*（arXiv 公开论文：`1601.00991`；检索时适度降权，默认以去公式化机制卡片展示以防锚定）
  - 精选中文量价因子书籍、行为金融/市场微观结构读物或公开券商金工专题研报（1–2 份）
- **衰减修正方法论库（`remediation`）**
  - 石川、刘洋溢、连祥斌，《因子投资：方法与实践》
  - Marcos López de Prado, *Advances in Financial Machine Learning*
  - Richard Grinold & Ronald Kahn, *Active Portfolio Management*

```bash
python -m pip install -e ".[rag]"  # 含 EPUB 解析依赖；Docling PDF 解析另装 .[parse]
# 构建双库向量 (FAISS) + 稀疏 (BM25) 索引与元数据卡片
python scripts/ingest_books.py --config configs/rag.yaml
```

EPUB 支持未加密 EPUB 2/3 主书脊中的 XHTML 正文，包括中文。引文使用 EPUB 文件、包内文档、文本块和字符位置，不冒充印刷页码。建库仍调用配置好的标注和嵌入服务；先用[独立目录试导入](docs/rag-ingestion.md)，避免重建现有库。

正式双库可选用 [Build Plan 发布流程](docs/rag-planned-build.md)：用 Poppler 或 macOS Vision 提取 PDF，在本地构建机制卡、原样导入认证修正库，并在切换版本前验收两库。原建库命令保持兼容。

> **无需密钥的研究链路验收**：装好 `.[dev,all]` 后运行 `python -m pytest tests/integration`。该测试使用合成行情和脚本化模型响应，实际经过 Qlib、LangGraph、子进程沙箱和诊断；不创建 Test provider。真实 RAG 实验另需自备合法语料、市场数据以及模型端点。

---

## 运行顺序与复现指令

> 以下为正式运行顺序。[数据准备](docs/m1-data.md)、[回测口径](docs/m1-backtest.md)和[矩阵终评手册](docs/m6-experiments.md)列出输入条件与恢复方法。

```bash
# 1. 运行核心单元测试（防未来函数 AST/截断测试、沙箱超时、Test 时间锁）
pytest tests/

# 2. 单组进化冒烟测试（仅使用 Train + Valid）
python scripts/run_evolution.py --config configs/ablations/full.yaml --budget 9 --exp-id smoke_test

# 3. 运行 4 组等预算消融实验（默认每组评估预算 B=50，支持 --resume 断点续跑）
python scripts/run_ablations.py --runs-dir runs/matrix-01 --budget 50

# 4. 冻结所有参数后，一次性在封存 Test 集与 CSI500 上执行最终评估
python scripts/run_ablations.py --runs-dir runs/matrix-01 --budget 50 --evaluate-frozen

# 5. 导出论文/汇报用 Markdown 表格与图表
python scripts/export_report.py --runs-dir runs/matrix-01 --out-dir reports/matrix-01 --figures

# 6. 启动 Web 看板（离线回放 + 单因子 SSE 实时演示）
BOOKALPHA_RUNS_DIR=runs/matrix-01 uvicorn backend.app.main:app --port 8000
# 在另一终端执行；只做离线回放时 API 的目录可改为 tests/fixtures/runs
npm --prefix frontend run dev
```

---

## 实验与评测设计

### 等预算消融矩阵（主实验 `CSI300`，5 日开盘收益标签）

| 实验组 | 灵感库 RAG | 方法论库 RAG | 6 维衰减诊断 | 迭代修正 | 验证目标 |
| --- | :---: | :---: | :---: | :---: | --- |
| `Alpha158` | — | — | — | — | 传统开源量价因子基线 |
| `w/o RAG` | ✗ | ✗ | ✓ | ✓ | 量化书籍 RAG 对收益、原创度（`max_corr_alpha158`）与可解释性的独立增益 |
| `w/o Evolution` | ✓ | ✗ | ✗ | ✗（单步采样） | 迭代修正闭环 vs 同预算暴力抽样 |
| `w/o Diagnosis` | ✓ | ✗ | ✗（仅裸指标） | ✓ | 6 维衰减诊断 + 方法论库的真实价值 |
| `Full System` | ✓ | ✓ | ✓ | ✓ | 完整系统表现（含 `CSI500` 泛化） |

### 多因子合成与交易成本口径
- **三口径合成**：等权 / 滚动 120 日 `RankICIR` 线性合成、Qlib `LGBModel` 合成、`Alpha158 + AutoFactors` 增量叠加检验。
- **交易规则**：Qlib `TopkDropoutStrategy`（CSI300：`topk=30, n_drop=5`；CSI500：`topk=50, n_drop=8`），$t+1$ 开盘价撮合，买入佣金 `0.03%`，卖出佣金 `0.03%` + 印花税 `0.05%`，单边滑点 `0.05%`，启用涨跌停与停牌过滤。

---

## 团队分工

> 最终名单与实际贡献请于提交前更新填写。

| 模块代号 | 负责模块 | 主要职责 | 负责人 |
| --- | --- | --- | --- |
| M1 | 数据与 Qlib 实盘 | 行情/行业/市值构建、Test 隔离锁、三口径合成与 Qlib 回测、`Alpha158` 基线 | 待填写 |
| M2 | 书籍双库 RAG | 公式级 PDF 解析、机制优先卡片与三档 `transferability` 标注、软标注混排与双库 ReAct 工具 | 待填写 |
| M3 | 沙箱与衰减诊断 | `quant_ops`（含 `ts_beta`/加权均值）、子进程沙箱、双层防未来函数、6 维衰减诊断与原创度统计 | 待填写 |
| M4 | Agent 编排与进化 | `LangGraph` 状态图、4 角色两段式输出、两层解耦 Critic、探索配额、进化树回滚与记忆、Token 追踪 | 待填写 |
| M5 | 全栈可视化 | FastAPI（REST + SSE）、React/Vite 交互式进化树与诊断看板 | 待填写 |
| M6 | 实验与报告统筹 | 等预算消融实验、CSI500 泛化、`derivation_type` 原创度分析、案例经济学叙事、报告与 PPT | 待填写 |

---

## 参考论文与开源致谢

本项目为轻量级自研实现，设计思想显式参考以下论文与开源项目：
- **R&D-Agent-Quant**: *A Multi-Agent Framework for Data-Centric Factors and Model Joint Optimization* (NeurIPS 2025)
- **AlphaAgent**: *LLM-Driven Alpha Mining with Regularized Exploration to Counteract Alpha Decay* (KDD 2025)
- **FinCon**: *A Synthesized LLM Multi-Agent System with Conceptual Verbal Reinforcement for Financial Decision Making* (NeurIPS 2024)
- **Qlib**: Microsoft AI-oriented Quantitative Investment Platform
- **Karpathy's AutoResearch**: 极简 Keep-or-Revert 自动化实验迭代范式
