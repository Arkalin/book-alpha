# BookAlpha 系统设计文档

| 属性 | 说明 |
| --- | --- |
| **项目名称** | BookAlpha |
| **文档版本** | v1.0 |
| **文档状态** | Draft（架构与接口规范） |
| **适用范围** | `book-alpha` 仓库核心模块、实验评测协议与可视化服务 |
| **关联文档** | [README.md](../README.md) |

---

## 1. 概述

### 1.1 背景与问题定义

基于大语言模型（LLM）的自动化因子挖掘常面临三类典型问题：

1. **假设缺乏可追溯机制与同质化**：仅依赖模型参数记忆生成因子时，经济学解释容易流于事后编造；若直接接入公式级 RAG 并强制逐字忠实，又容易使模型退化为公开拥挤公式的复现器。
2. **反馈信号过粗**：仅将裸 `IC` 或 `Sharpe` 回传给 LLM 进行迭代，模型难以区分衰减源于窗口过短、风格暴露漂移、交易成本侵蚀还是极端值驱动，容易陷入盲目微调常数的过拟合循环。
3. **数据泄漏与实盘口径失真**：前视偏差、幸存者偏差、收盘价撮合假设、忽略涨跌停与交易费用，以及在测试集上反复调参，都会高估策略样本外表现。

`BookAlpha` 围绕上述问题设计了一套**轻量级、可追溯、抗泄漏的自主 Alpha 因子研发闭环**：

```text
提出因子猜想 (Researcher + 灵感库 RAG / 自主探索配额)
  → 蓝军两层解耦审查 (Critic: 锚点忠实度 + 推演反照抄 / 常识 / 防窥探)
  → 生成受限 Python 因子代码 (Coder + quant_ops)
  → 子进程沙箱与双层防未来函数校验 (AST 静态 + 截断/扰动动态校验)
  → 6 维定量 IC 衰减诊断 (时序 / 周期 / Regime / 风格残差 / 换手成本 / 分布不对称)
  → 检索修正理论或互补灵感 (Diagnostician + 方法论库/灵感库 RAG)
  → 修正因子代码或劣变回滚 (Keep-or-Revert 进化树)
```

### 1.2 设计目标

- **灵感启发而非能力设限**：双库书籍 RAG 负责提供经济学机制与方法论锚点，同时通过机制优先卡片、三档可迁移性软标注、探索配额与两层解耦审查，保留模型的代理变量迁移、跨章融合与原创推导空间。
- **确定性定量诊断驱动迭代**：用结构化的 6 维 IC 衰减画像替代粗粒度指标反馈，将“为什么失效”显式编码为症状标签，并与修正历史一同沉淀到经验记忆库。
- **严格的防泄漏与实盘约束**：在代码层强制隔离 `Test` 集与收益标签边界缓冲，通过 AST 静态检查与动态截断/扰动测试双重拦截未来函数，并在 Qlib 中接入真实 A 股费率、滑点、涨跌停与 T+1 约束。
- **公平可复现的实验协议**：所有超参、切分日期、费率与探索配额外置到 `configs/*.yaml`；固定随机种子；以等评估预算 $B$ 的消融实验独立衡量各模块增益，并报告多重检验校正与原创度指标。
- **可审计的全链路记录**：完整落盘包含失败、驳回与回滚分支在内的进化树、原文引用、代码 `diff` 与 API Token 消耗，不隐瞒负向结果。

### 1.3 非目标与范围边界（Non-Goals）

- **不包含基本面/另类数据 PIT 工程**：首版聚焦 A 股日频量价、换手率、流通市值、行业分类与历史交易状态，不引入财报公告日 Point-in-Time 对齐、L2 逐笔订单簿或新闻舆情流。
- **不涉及实盘交易执行系统**：回测与组合评价在 Qlib 离线环境中完成，不包含券商柜台对接、实盘下单或盘中风控模块。
- **不随仓库分发受版权保护语料与商业行情**：仓库仅包含代码、配置模板与建库脚本，书籍 PDF 与行情数据需由使用者本地准备。
- **不对样本外收益做先验保证**：在真实 A 股市场（尤其是风格剧烈切换区间）中，小规模自动挖掘因子未必在所有指标上优于 `Alpha158`；系统设计目标在于提供严谨、可检验的研究框架与客观对照证据。

---

## 2. 关键架构决策

| 设计维度 | 选定方案 | 决策依据与权衡 |
| --- | --- | --- |
| **实现路线** | 自研轻量框架（Python + LangGraph + Qlib） | 相比直接二次开发重型框架，状态机、记忆结构与日志格式更可控，便于做细粒度消融；核心范式显式借鉴 `R&D-Agent-Quant`、`AlphaAgent` 与 `AutoResearch` |
| **市场与数据字段** | A 股日频量价 + 换手率 + 流通市值 + 申万一级行业 + 历史交易状态 | 避免财务公告日 PIT 引入额外复杂度；保留行业/市值中性化与风格归因能力；严格因果暴露 $\le t$ 日涨跌停与停牌状态以支持合法情绪/摩擦特征 |
| **股票池与成分股** | 主实验 `CSI300` + 跨池泛化 `CSI500`，使用历史动态成分股 | 消除幸存者偏差，并检验因子在不同市值与流动性分层间的迁移能力 |
| **时间切分与隔离** | `Train` / `Valid` / `Test` 三段切分，`Test` 集物理封存 | 进化与诊断闭环仅能访问 `Train + Valid`（含收益标签边界缓冲），`Test` 仅在所有参数冻结后单次评估 |
| **主预测标签** | 5 日远期开盘收益 `Ref($open, -6)/Ref($open, -1) - 1` | 消除收盘价撮合偷价偏差；匹配周频调仓与较低换手要求；与 `Alpha158` 基线同口径对齐 |
| **RAG 语料组织** | 双库分治：`alpha_idea`（灵感库）+ `remediation`（方法论库） | 区分假设生成与衰减修正两类检索意图；同时允许 Agent 按需跨库调用，避免修正阶段局限于后处理模板 |
| **RAG 检索与防锚定** | 公式级解析 + 混合检索（FAISS + BM25 + Rerank）+ **机制优先卡片 & 三档软标注混排** | 保留 LaTeX 公式原貌供按需查阅与核查；以 `direct / proxyable / non_transferable` 软标注替代字段硬过滤，保留可做日频代理迁移的跨源灵感；默认返回去公式化摘要抑制抄袭锚定 |
| **因子表示与沙箱** | 受限 Python 函数 + `quant_ops` 向量化算子库 + 子进程隔离 | 相比固定表达式树，表达力覆盖中性化、分域、条件交互与时间平滑；通过 AST 静态 + 动态截断/扰动双层校验防未来函数 |
| **衰减诊断引擎** | 确定性 6 维定量诊断 + 症状标签路由 + `Alpha158` 相关性监控 | 降低纯 LLM 归因的不确定性；用低开销向量化指标驱动结构性修改，同时追踪与公开因子库的重叠度 |
| **Multi-Agent 审查** | 4 角色编排 + **两层解耦蓝军审查**（1 轮） | `Critic` 仅对 `source_claim` 核查引用忠实度、对 `creative_extension` 审查金融逻辑并拦截 1:1 懒惰复现，兼顾防幻觉与原创度 |
| **进化搜索策略** | 带 `Keep-or-Revert` 回滚的进化树 + 失败经验库 + 探索配额 | 防止劣变累积并保留完整失败谱系；按配额混合单源改写、跨章杂交与无锚自主原创，章节覆盖度仅作软性去扎堆提示 |
| **因子合成与回测** | 三口径齐报（线性等权/滚动 ICIR、LightGBM、`Alpha158` 增量叠加） | 区分因子自身信号与非线性模型拟合贡献，验证相对现有因子库的独立增量价值 |
| **消融评测协议** | 4 组等预算消融（`w/o RAG`、`w/o Evolution`、`w/o Diagnosis`、`Full`）+ `Alpha158` | 统一候选因子评估预算 $B$，控制算力与搜索次数变量，独立验证 RAG、迭代闭环与诊断模块的边际贡献 |
| **模型调用方式** | OpenAI 兼容 API（按角色分级路由）+ API Embedding/Rerank | 本地 CPU 即可完成数据与回测计算；解耦模型供应商，内置重试与 Token/费用统计 |
| **可视化与交互** | FastAPI（REST + SSE）+ React/Vite，离线回放优先 | 批量实验通过 CLI 异步落盘确保稳定可复现；Web 端默认读取离线产物，可选提供单因子轻量 SSE 实时流 |

---

## 3. 系统总体架构

### 3.1 分层架构

```mermaid
flowchart TD
    subgraph Offline["离线准备层 (Offline Ingestion)"]
        PDF["量化书籍 PDF / 论文"] --> Parse["公式级解析 MinerU / Docling"]
        Parse --> Meta["语义切片 + 机制卡片蒸馏 + 可迁移性/症状标注"]
        Meta --> DB1["因子灵感库 alpha_idea (FAISS + BM25)"]
        Meta --> DB2["方法论库 remediation (FAISS + BM25)"]
        RawData["A 股行情 / 行业 / 市值 / 动态成分股"] --> QlibBin["Qlib Bin 数据集 (CSI300 / CSI500)"]
    end

    subgraph Loop["自主进化闭环 (LangGraph, 仅可见 Train + Valid)"]
        Mem["全局记忆: 进化树 + 失败经验库 + 软性章节覆盖度"] --> Res["假设研究员 Researcher"]
        DB1 -. "ReAct: search_alpha_ideas (软标注混排/机制卡片)" .-> Res
        DB2 -. "可选查阅去噪/风险方法论" .-> Res
        Res -->|"HypothesisSpec (source_claim + creative_extension)"| Critic["蓝军审查员 Critic (两层解耦)"]
        Critic -->|"REJECT 重写 (最多 1 次)"| Res
        Critic -->|"APPROVE"| Coder["量化工程师 Coder"]
        Coder -->|"compute_factor(df)"| Sandbox["子进程安全沙箱 + 双层防未来函数"]
        Sandbox -->|"报错自修复 (最多 3 次)"| Coder
        Sandbox -->|"合法因子序列"| Eval["单因子评估 + 6 维 IC 衰减诊断引擎"]
        Eval -->|"DiagnosisReport + 症状标签"| Diag["衰减诊断师 Diagnostician"]
        DB2 -. "ReAct: search_remediation (症状路由)" .-> Diag
        DB1 -. "条件重构时引入互补信号" .-> Diag
        Diag -->|"ACCEPT"| Pool["已入池因子库 (低相关/门控校验)"]
        Diag -->|"REFINE (附 Keep-or-Revert 回滚)"| Critic
        Diag -->|"ABANDON"| Mem
        Diag -->|"更新节点与经验"| Mem
    end

    subgraph Verify["最终实证层 (物理隔离 Test 集, 冻结后单次执行)"]
        Pool --> Synth["三口径合成: 等权/ICIR + LightGBM + Alpha158 叠加"]
        QlibBin --> Synth
        Synth --> QBT["Qlib TopkDropout 回测 (含费率/滑点/涨跌停/T+1)"]
        QBT --> Artifacts["落盘 runs/exp_id/ (轨迹/代码/诊断/净值/用量)"]
    end

    subgraph UI["展示与服务层"]
        Artifacts --> API["FastAPI 后端 (REST + SSE)"]
        Loop -. "可选单因子实时流" .-> API
        API --> Web["React + Vite 前端看板"]
    end
```

### 3.2 单因子进化状态机

```mermaid
stateDiagram-v2
    [*] --> Hypothesis: 按探索配额选题 (单源改写 / 跨章杂交 / 自主原创)
    Hypothesis --> CriticReview: 输出 HypothesisSpec (source_claim + creative_extension)
    CriticReview --> Hypothesis: REJECT (最多重写 1 轮)
    CriticReview --> Coding: APPROVE
    Coding --> SandboxCheck: 生成受限 Python 代码
    SandboxCheck --> Coding: FAIL 语法/超时/NaN/未来函数 (最多重试 3 轮)
    SandboxCheck --> Abandoned: 超出修复次数上限
    SandboxCheck --> Diagnosing: PASS 双层校验与健康度检查
    Diagnosing --> EvaluateGate: 计算 Train/Valid 6 维衰减画像与复合适应度
    EvaluateGate --> Accepted: 满足入池门控 + 相关性阈值
    EvaluateGate --> Abandoned: 达到最大轮数 K 或无改进潜力
    EvaluateGate --> RevisionPlan: REFINE (若本轮劣于最优父节点则 Revert 回滚)
    RevisionPlan --> CriticReview: 检索方法论库/灵感库生成结构性修改方案
    Accepted --> [*]
    Abandoned --> [*]
```

> 注：若 `CriticReview` 在重写 1 轮后仍未通过，该节点标记为 `ABANDONED` 并记录 `reject_reason_category` 后退出当前分支，避免无限循环消耗预算；预算计数器 $B$ 仅在进入 `Diagnosing`（产生 `Valid` 集定量反馈）时递增。

---

## 4. 模块详细设计与接口契约

### 4.1 数据层与时间隔离规范

1. **数据源与复权口径**
   - 基础日频行情通过 Qlib 社区维护 A 股数据包（如 `chenditc/investment_data`）或 `Baostock / AkShare / Tushare` 获取，转换为标准 Qlib bin 格式。
   - 价格与成交量字段须保持一致的复权因子处理；涨跌停状态判定必须基于**原始未复权价格**及对应板块涨跌停幅度（主板 10%、创业板/科创板 20%、ST 5%，兼顾注册制实施日期切换）。
   - 股票池采用包含历史真实调入/调出日期的动态成分股列表（`csi300.txt`、`csi500.txt`）。

2. **字段 Schema（`MultiIndex: (datetime, instrument)`，按索引升序排列）**
   - 暴露给因子函数的标准字段白名单 `AVAILABLE_FIELDS`：
     - **基础量价**：`open`, `high`, `low`, `close`, `volume`, `vwap`, `amount`
     - **横截面补充**：`turnover`（换手率）, `market_cap`（流通市值）, `industry`（申万一级行业编码）
     - **历史交易状态（严格因果，仅限 $\le t$ 日收盘已知状态）**：`is_limit_up`, `is_limit_down`, `is_suspended`（用于合法构造历史连板、触板、炸板与停牌恢复等 A 股特征，避免依赖复权 OHLC 近似推断不同板块涨跌停边界）
   - **回测/诊断专用辅助列（不暴露给因子函数）**：$t+1$ 日开盘涨跌停/停牌撮合状态、`is_st`。

3. **收益标签（Label）**
   - **主标签（5 日远期开盘收益）**：
     $$y_{i,t}^{(5)} = \frac{\text{open}_{i,t+6}}{\text{open}_{i,t+1}} - 1$$
     语义为：$t$ 日收盘后生成因子信号，$t+1$ 日开盘价买入，$t+6$ 日开盘价卖出。
   - **诊断辅助标签**：$h \in \{1, 2, 3, 5, 10, 20\}$ 日远期开盘收益 $y_{i,t}^{(h)} = \text{open}_{i,t+h+1}/\text{open}_{i,t+1} - 1$，用于计算周期（Horizon）IC 衰减曲线。

4. **三段物理隔离与标签边界缓冲**
   - 默认切分（可在 `configs/base.yaml` 调整，实验开始后须冻结）：
     - `Train`：`2016-01-01` – `2020-12-31`
     - `Valid`：`2021-01-01` – `2023-12-31`
     - `Test`：`2024-01-01` – `2025-12-31`（或本地数据最新可用交易日）
   - **代码硬约束**：
     - `FactorEvaluator(mode="evolution")` 强制截断行情数据 `datetime <= VALID_END_DATE`，进化模块不持有 `Test` 数据访问路径或权限。
     - **逐周期标签掩码**：对于主标签（$h=5$），`Valid` 集末尾 6 个交易日的标签强制置 `NaN`；对于诊断辅助标签（如 $h=10, 20$），任何满足 $t + h + 1$ 越过 `VALID_END_DATE` 的样本同样强制置 `NaN`，杜绝通过远期标签末端窥探 `Test` 初期行情。
     - `Test` 集仅由独立脚本 `scripts/evaluate_test.py` 在 Prompt、已训练的模型参数、阈值、因子池和合成规则冻结后执行单次评估。滚动 RankICIR 的窗口和滞后期随配置冻结，每个交易日的组合权重按 §4.6 的规则计算。

---

### 4.2 双库书籍 RAG 模块

1. **语料定位与双库划分**（仅记录书目清单，不分发 PDF 原件）
   - **因子灵感库（`alpha_idea`）**：侧重可启发日频量价/换手/市值/行业因子设计的经济学机制（包含可构造日频代理变量的跨频段/跨源机制）。
     1. Igor Tulchinsky, *Finding Alphas: A Quantitative Approach to Building Trading Strategies*
     2. Zura Kakushadze & Juan Andrés Serur, *151 Trading Strategies*（arXiv 公开预印本，聚焦股票横截面量价与事件机制章节）
     3. Zura Kakushadze, *101 Formulaic Alphas*（arXiv: `1601.00991`；纯公式清单存在较强锚定效应，检索阶段适度降权，默认经机制卡片抽象后再暴露）
     4. 1–2 本/套中文量价因子书籍、行为金融/市场微观结构文献或公开券商金工专题研报
   - **衰减修正方法论库（`remediation`）**：侧重去噪、特征变换、风险归因、抗衰减与多重检验控制。
     1. 石川、刘洋溢、连祥斌，《因子投资：方法与实践》
     2. Marcos López de Prado, *Advances in Financial Machine Learning*
     3. Richard Grinold & Ronald Kahn, *Active Portfolio Management*
     4. Giuseppe Paleologo, *Advanced Portfolio Management*（可选补充）

2. **离线建库流水线（`scripts/ingest_books.py`）**
   - **公式级解析**：采用 `MinerU` 或 `Docling` 将 PDF 解析为 Markdown + LaTeX，保留章节标题层级与页码标记。
   - **语义层级切片**：按 `书名 → 章 → 节` 切分，目标长度 `600–1000` tokens、`overlap = 100` tokens；禁止从数学公式块或表格中间截断。
   - **元数据标注与机制优先卡片蒸馏**：利用 LLM 为每个 chunk 标注结构化元数据，并对核心因子/修正方法生成 `KnowledgeCard`，**显式分离抽象机制（`mechanism_summary`）与原始公式（`text`）**，默认优先返回去公式化的机制视图以抑制直接照抄。

3. **`ChunkMetadata` Schema**
   ```json
   {
     "chunk_id": "finding_alphas_ch07_p084_02",
     "library_type": "alpha_idea | remediation",
     "book": "Finding Alphas (2nd Ed.)",
     "chapter": "Ch.7 Alpha and Reversal",
     "page": 84,
     "factor_family": "reversal | momentum | volatility | liquidity | volume_price | higher_moment | structure | risk_control",
     "required_fields": ["open", "close", "volume", "vwap", "market_cap", "industry"],
     "unimplementable_fields": ["orderbook_l2"],
     "transferability": "direct | proxyable | non_transferable",
     "proxy_hints": ["(close-open)/(high-low)*amount", "vwap 相对高低点中枢偏离"],
     "decay_symptoms": ["FAST_HORIZON_DECAY", "COST_EROSION", "STYLE_BETA_DRIFT"],
     "has_formula": true,
     "is_formula_list": false,
     "is_card": false,
     "mechanism_summary": "去公式化的经济学直觉、市场摩擦/行为偏差、适用状态与失效条件摘要",
     "text": "原始 Markdown+LaTeX 文本（含公式，按需展开及供 Critic 核查）"
   }
   ```
   **三档 `transferability` 定义**：
   - `direct`：仅依赖 `AVAILABLE_FIELDS`，可直接实现。
   - `proxyable`：缺少原始字段（如 `orderbook_l2`、`analyst_eps`、新闻情绪），但核心经济学机制可借助日频量价、换手、振幅、跳空或涨跌停状态构造合理代理变量。
   - `non_transferable`：无法映射到 A 股现货单股票的段落（如纯期权希腊字母定价、利率期限结构、期货展期收益）。

4. **双路混合检索与软标注混排**
   - **稠密检索**：本地 `FAISS` 索引 + `BAAI/bge-m3` API（支持中英跨语言召回）。
   - **稀疏检索**：`rank_bm25`（英文词元 + `jieba` 中文分词 + 保留 LaTeX 算子符号）。
   - **融合与精排**：RRF 倒排融合（Top-20）→ 仅过滤 `transferability == "non_transferable"` → `bge-reranker-v2-m3` 精排 → 对 `is_formula_list == true` 施加配置化降权系数 → 按配额混排输出 Top-5（默认 `3 direct + 2 proxyable`，任一档不足时由另一档补足），附完整 `citation` 字符串。

5. **Agent ReAct 工具接口（双库互通）**
   ```python
   def search_alpha_ideas(
       query: str,
       factor_family: str | None = None,
       exclude_chapters: list[str] | None = None,
       view: Literal["mechanism_card", "raw_chunk"] = "mechanism_card",
       include_proxyable: bool = True,
       top_k: int = 5,
   ) -> list[RetrievalResult]: ...

   def search_remediation(
       symptoms: list[str],
       query: str,
       top_k: int = 5,
   ) -> list[RetrievalResult]: ...

   def get_chapter_context(
       chunk_id: str,
       window: int = 1,
       include_raw_formula: bool = True,
   ) -> ChapterContext: ...
   ```
   - `Researcher` 主调 `search_alpha_ideas`（默认 `view="mechanism_card"` 遮蔽常数与成套公式），亦可按需调用 `search_remediation` 在初始构思阶段融入去噪或风险调整思想。
   - `Diagnostician` 主调 `search_remediation`，当常规后处理收益枯竭或信号偏弱时，可跨库调用 `search_alpha_ideas` 引入互补条件信号。
   - `Critic` 通过 `get_chapter_context(..., include_raw_formula=True)` 获取完整原文以核查 `source_claim`。

---

### 4.3 因子代码表示与安全沙箱

1. **因子函数契约**
   ```python
   import numpy as np
   import pandas as pd
   from bookalpha.sandbox import quant_ops as ops

   def compute_factor(df: pd.DataFrame) -> pd.Series:
       """
       Args:
           df: MultiIndex (datetime, instrument), sorted ascending.
               Columns: open, high, low, close, volume, vwap, amount,
                        turnover, market_cap, industry,
                        is_limit_up, is_limit_down, is_suspended (strictly <= t).
       Returns:
           pd.Series indexed identically to df.index, dtype float64,
           representing the cross-sectional signal known strictly at day-t close.
       """
   ```

2. **内置向量化算子库（`src/bookalpha/sandbox/quant_ops.py`）**
   - **时序算子（按 `instrument` 分组，严格因果）**：`ts_delay(s, d)`（强制 `d >= 0`）、`ts_delta(s, d)`、`ts_mean`、`ts_std`、`ts_rank`、`ts_zscore`、`ts_corr`、`ts_cov`、`ts_beta(y, x, window)`、`ts_skew`、`ts_kurt`、`ts_decay_linear`、`ts_ema`、`ts_ols_resid`、`ts_max`、`ts_min`、`ts_argmax`、`frac_diff(s, d, window)`。
   - **横截面算子（按 `datetime` 分组）**：`cs_rank`、`cs_zscore`、`cs_demean`、`cs_weighted_mean(s, weight)`、`cs_winsorize_mad(s, n=3.0)`、`cs_group_demean(s, industry)`、`cs_group_weighted_mean(s, industry, weight)`、`cs_group_rank(s, industry)`、`cs_neutralize(s, industry, log_mcap, extra_exposures=None)`、`cs_resid(y, x)`。
   - 说明：封装 `ts_beta` 与横截面/行业加权均值算子，避免模型在实现市场相对收益或特质波动逻辑时因手写冗长代码而被 `AST_nodes` 惩罚项误伤。

3. **子进程安全隔离**
   - 每次因子执行在独立子进程中运行，施加 CPU/墙钟超时（默认 `30s`）与内存上限限制。
   - 导入白名单：`numpy`、`pandas`、`scipy.stats`、`math`、`bookalpha.sandbox.quant_ops`。
   - 显式禁用：`os`、`sys`、`subprocess`、`pathlib`、`socket`、`urllib`、`requests`、`importlib` 以及内建 `open`、`eval`、`exec`、`compile`、`__import__`。

4. **双层防未来函数校验**
   - **第一层（AST 静态分析）**：
     - 拦截 `.shift(k)`、`.diff(k)`、`.pct_change(k)` 中 `k < 0` 或无法静态确认非负的表达式；
     - 拦截 `.bfill()`、`fillna(method="bfill" | "backfill")`、`.rolling(..., center=True)`、全局无 `groupby` 的 `.mean()/.std()/.rank()/.quantile()` 以及 `[::-1]` 倒序切片；
     - 计算 `ast_nodes`（节点总数）、嵌套深度、`num_constants`（数值常量个数）及与父版本的结构 `edit_distance`（若前后版本仅数值常量变化，直接拦截）；当所引原文包含可解析的标准公式时，可选计算 `ast_dist_to_source`（否则记为 `null`）。
   - **第二层（动态截断与扰动一致性测试）**：
     - 抽取子样本（默认 30 只股票 × 200 个交易日）与分割点 $t_0$；
     - 分别运行 `s_full = compute_factor(df_sub)`、截断版本 `s_trunc = compute_factor(df_sub[t <= t_0])` 与未来扰动版本 `s_pert`（对 $t > t_0$ 的数值列施加随机大幅乘性扰动，并随机翻转布尔状态列 `is_limit_up` / `is_limit_down` / `is_suspended`）；
     - 断言 `s_full[t <= t_0]` 与 `s_trunc`、`s_pert[t <= t_0]` 均满足 `np.allclose(..., equal_nan=True, atol=1e-8)`；任一违例即判定存在隐蔽前视偏差，并返回首个不一致交易日给 `Coder` 修复。

5. **输出健康度校验**
   - 索引与 `df.index` 严格一致且为数值类型；
   - 有效覆盖率（非 `NaN` 且非 `Inf`）$\ge 70\%$（剔除预热窗口后）；
   - 每日横截面标准差 $> 10^{-8}$（过滤常数因子）。

---

### 4.4 确定性 6 维 IC 衰减诊断引擎

所有诊断指标仅在 `Train` 与 `Valid`（经标签边界掩码后）上向量化计算，输出结构化 `DiagnosisReport` JSON：

| 维度 | 核心定量指标 | 症状标签枚举（`decay_symptom`） | 典型修正方向 |
| --- | --- | --- | --- |
| **1. 时序衰减** | 分年度 IC / RankIC、滚动 60/120 日 IC 斜率、$\text{IC}_{\text{valid}} / \text{IC}_{\text{train}}$ 保留率、符号一致性 | `OVERFIT_DROP`, `SIGN_FLIP`, `TEMPORAL_DECAY` | 调整/自适应窗口、削减冗余项、引入状态条件、放弃伪规律 |
| **2. 周期衰减** | $h \in \{1, 2, 3, 5, 10, 20\}$ RankIC 曲线、$\text{AR}(1)$ 自相关、信号半衰期 | `FAST_HORIZON_DECAY`, `TOO_SLOW_LAG` | `ts_ema` / `ts_decay_linear` 平滑、加长回望窗口、趋势过滤 |
| **3. 市场状态分域** | 按 CSI300 牛/熊/震荡、高/低波动、放量/缩量切片的条件 RankIC 与 ICIR | `REGIME_SENSITIVE`, `HIGH_VOL_CRASH` | 波动率倒数缩放、成交额加权、上下行非对称分解 |
| **4. 行业与风格归因** | 原始 RankIC vs 对行业 + 对数市值 + 20 日波动 + 20 日换手 + 20 日动量正交化后的残差 RankIC；各风格暴露相关性 | `STYLE_BETA_DRIFT`, `INDUSTRY_CONCENTRATION` | `cs_group_demean` 行业内排序、`cs_neutralize` 回归取残差、剥离特质项 |
| **5. 换手与成本侵蚀** | Top-30 等权日均换手率、毛/净年化与 Sharpe 差值、剔除涨跌停后可交易 RankIC 损耗 | `COST_EROSION`, `ILLIQUID_LIMIT_TRAP` | 信号时间平滑、缓冲过滤、流动性加权、规避一字板追高 |
| **6. 分布与多空不对称** | `|IC - RankIC|` 偏离度、偏度/峰度、5/10 分组 Spearman 单调性、Top 组与 Bottom 组超额占比 | `OUTLIER_NONLINEAR`, `SHORT_SIDE_ONLY`, `NON_MONOTONIC` | MAD 去极值、横截面 Rank/单调变换、非对称多头增强、分段重构 |
| **辅助：冗余与原创度** | 池内最大绝对截面相关性 `max_pool_corr` 及对应因子 ID；与 `Alpha158` 的最大绝对截面相关性 `max_corr_alpha158` | `HIGH_REDUNDANCY` | 对已有因子做 `cs_resid` 正交化或切换探索方向（`max_corr_alpha158` 仅落盘监控，不设硬淘汰锁） |

**方向统一规则**：若 `Train` 与 `Valid` 均为显著负 RankIC，自动记录 `sign = -1` 统一翻转信号方向；**禁止仅依据 `Valid` 单独翻号**。

**复合适应度函数**（用于 `Keep-or-Revert` 节点择优，借鉴 `AlphaAgent` 正则化思想）：

$$S(f) = \text{RankICIR}_{\text{valid}} + 0.5\,\text{RankICIR}_{\text{resid,valid}} - \lambda_{\text{decay}}\max\!\left(0, \frac{\text{IC}_{\text{train}} - \text{IC}_{\text{valid}}}{|\text{IC}_{\text{train}}| + \epsilon}\right) - \lambda_{\text{to}}\,\text{Turnover}_{\text{valid}} - \lambda_{\text{cplx}}\,\max(0, \text{AST}_{\text{nodes}} - N_0) - \lambda_{\text{corr}}\,\max(0, \rho_{\max} - 0.5)$$

> 其中所有惩罚系数 $\lambda_\cdot$、复杂度基线 $N_0$ 与 $\epsilon$ 统一定义在 `configs/evolution.yaml` 中，并在正式消融实验前冻结。

**`ACCEPT` 入池硬门控**（初版参考阈值，须在正式实验前于 `configs/evolution.yaml` 冻结）：
- `Train` 与 `Valid` 信号方向一致（无 `SIGN_FLIP`）；
- $|\text{RankIC}_{\text{valid}}| \ge 0.020$ 且 $|\text{RankICIR}_{\text{valid}}| \ge 0.20$；
- 行业市值中性化残差 $|\text{RankIC}_{\text{resid,valid}}| \ge 0.012$；
- 5 分组多头端超额收益为正（避免纯空头端驱动）；
- `max_pool_corr < 0.70` 且通过全部沙箱与防未来函数校验。

---

### 4.5 Multi-Agent 编排与进化记忆

#### 1. 种子探索配额机制（`configs/evolution.yaml`）

为防止搜索空间坍缩为书本目录枚举，新种子按配置配额分配探索模式：

| 探索模式 | 建议配额 | 检索约束 | 目标 |
| --- | :---: | --- | --- |
| **单源改写 / 代理迁移** | 40%–50% | 从 1 条 `direct` 或 `proxyable` 机制卡片出发 | 结合 A 股微结构重构或构造日频代理变量 |
| **多源跨章杂交（`cross_synthesis`）** | 25%–30% | 召回 2 条不同因子族或书目的机制卡片 | 构造条件化、交互式或非线性组合机制 |
| **无锚自主原创（`first_principles`）** | 20%–30% | 不强制引用书目 chunk | 基于金融第一性原理与失败经验反思自主命题 |

#### 2. 角色分工与核心 Schema

- **`Researcher`（假设研究员）**：读取当前因子池分布、相关性空白区、软性章节覆盖度提示与失败经验摘要；通过 ReAct 调用 `search_alpha_ideas`（可选调用 `search_remediation`），输出两段式 `HypothesisSpec`：
  ```json
  {
    "name": "string",
    "factor_family": "string",
    "derivation_type": "replication | proxy_adaptation | cross_synthesis | structural_twist | first_principles",
    "source_claim": [
      {
        "chunk_id": "string",
        "book": "string",
        "page": 84,
        "summary": "准确转述原书机制或观点（first_principles 模式可为空列表）"
      }
    ],
    "creative_extension": {
      "delta_from_source": "相对原文的改动点或自主推导起点",
      "proxy_mapping": "若引用 proxyable 段落，说明缺省字段到日频字段的代理依据",
      "economic_mechanism": "A 股市场下的经济学/行为金融机制",
      "formula_latex": "目标因子数学表达",
      "expected_failure_modes": ["预期失效的市场环境"]
    }
  }
  ```

- **`Critic`（蓝军审查员 — 两层解耦审查）**：接收 `HypothesisSpec`（或 `RevisionPlan`）及对应 RAG 原始 chunk 全文，执行最多 1 轮质询：
  1. **锚点忠实度核查（仅作用于 `source_claim`）**：核对书名、页码与原书观点是否准确，严禁杜撰或篡改原文；**不得将 `creative_extension` 中的合理外推误判为引用幻觉**。
  2. **创新度与反照抄审查（作用于 `creative_extension`）**：鼓励代理迁移、跨章杂交与结构改进；**驳回纯 1:1 照抄公开拥挤公式（`derivation_type == "replication"` 且无实质结构适配）的提案**；对 `proxy_adaptation` 核查代理变量的经济学合理性。
  3. **金融常识与数据合规审查**：是否误用不可用字段、隐含未来偷价或依赖不可执行的纯做空逻辑。
  4. **防数据窥探审查（修正阶段）**：判断修改是否具备结构性理由，拦截纯窗口/常数微调。
  ```json
  {
    "decision": "APPROVE | REJECT",
    "reject_reason_category": "none | citation_hallucination | lazy_replication | weak_proxy | param_tweaking | logic_flaw | data_unavailable",
    "grounding_feedback": "针对 source_claim 的忠实度意见",
    "extension_feedback": "针对 creative_extension 的逻辑与创新度意见",
    "actionable_suggestions": ["具体修改建议"]
  }
  ```

- **`Coder`（量化工程师）**：将通过审查的方案实现为 `compute_factor(df)`；若沙箱校验失败（语法、异常、超时、健康度、AST 或动态一致性），结合 traceback 与违规日期自动修复（最多 3 轮）。

- **`Diagnostician`（衰减诊断师）**：阅读 `DiagnosisReport` 与同分支历史版本对比，主调 `search_remediation(symptoms=...)`；当常规后处理收益枯竭或原始信号偏弱时，允许跨库调用 `search_alpha_ideas` 引入互补条件信号，亦允许提出无强制书目绑定的原创结构修正。输出决策（`ACCEPT` / `REFINE` / `ABANDON`）及 `RevisionPlan`：
  ```json
  {
    "decision": "ACCEPT | REFINE | ABANDON",
    "base_node_id": "若本轮劣于历史最优父节点，指向最优父节点以触发 Revert",
    "attribution_summary": "基于 6 维诊断的衰减归因说明",
    "derivation_type": "proxy_adaptation | cross_synthesis | structural_twist | first_principles",
    "source_claim": [],
    "creative_extension": {
      "target_symptoms": ["FAST_HORIZON_DECAY"],
      "structural_changes": "明确的结构性修正算子与逻辑（禁止纯常数微调）",
      "formula_latex": "修正后的目标表达"
    }
  }
  ```

#### 3. 持久化与记忆文件（`runs/<exp_id>/`）

| 文件名 | 格式 | 核心内容 |
| --- | --- | --- |
| `manifest.json` | JSON | `RunManifest`：版本、实验与消融组、是否为 Mock、状态、评估预算和恢复游标 |
| `backtest/<universe>_<synthesis_mode>.json` | JSON | `BacktestSummary`：分段汇总及有序的 `daily` 净值、基准、超额收益、回撤与换手 |
| `evolution_tree.jsonl` | JSONL | 节点全量记录：`node_id`, `seed_id`, `parent_id`, `base_node_id`, `iteration`, `action`, `reverted_from`, `derivation_type`, `source_claim`, `creative_extension`, `critic_review`, `reject_reason_category`, `rag_citations`, `novelty_metrics`（`max_corr_alpha158`, `ast_dist_to_source`）, `code`, `code_diff`, `sandbox_report`, `diagnosis`, `fitness_score`, `status` |
| `experience_memory.jsonl` | JSONL | `factor_family + decay_symptoms + revision_type → delta_fitness / outcome`，按相似度摘要回注上下文 |
| `chapter_coverage.json` | JSON | 各书章节已探索次数与入池率，**仅作软性去扎堆提示**，与因子池相关性空白区共同引导选题 |
| `events.jsonl` | JSONL | 状态机细粒度事件流，同时用于离线回放与 SSE 实时推送 |
| `usage.json` | JSON | 按角色汇总的 API 请求数、重试次数、输入/输出 Token 与估算费用 |

#### 4. LLM 路由与计量（`configs/llm.yaml`）

- 统一使用 `openai` Python SDK（OpenAI 兼容协议），密钥与端点通过 `.env` 注入。
- 支持按角色独立配置模型与超时/重试策略：
  - `Researcher` / `Diagnostician`：优先配置推理能力较强的模型；
  - `Critic` / `Coder` / 离线标注：配置响应较快、结构化输出与代码能力稳定的模型；
  - `Embedding` / `Rerank`：`BAAI/bge-m3` / `BAAI/bge-reranker-v2-m3`（或同级别跨语言 API）。
- 实际 Token 与费用受模型定价、思考链长度、重试率及预算 $B$ 影响，由 `usage.json` 如实统计并在实验报告中披露。

---

### 4.6 因子合成、回测与消融评测协议

#### 1. Qlib 交易与成本假设（`configs/backtest.yaml`）

- **组合策略**：Qlib `TopkDropoutStrategy`（`CSI300`: `topk=30, n_drop=5`；`CSI500`: `topk=50, n_drop=8`）。
- **撮合口径**：$t$ 日收盘后生成信号，$t+1$ 日**开盘价**成交。
- **交易限制**：启用涨跌停过滤（按板块规则兼容 10% / 20% 涨跌幅，涨停不可买、跌停不可卖）、停牌过滤与 T+1 限制。
- **交易费用**：买入佣金 `0.03%`，卖出佣金 `0.03%` + 印花税 `0.05%`（现行 A 股标准，可附加 `0.10%` 印花税敏感性测试）+ 单边滑点 `0.05%`。

#### 2. 三口径因子合成

- **口径 A（线性可解释）**：入池因子经横截面 MAD 去极值、行业市值中性化与 Z-score 标准化后，分别报告**等权合成**与**滚动 120 日 `RankICIR` 加权合成**（权重仅使用 `[t-120, t-6]` 历史窗口，严格避免标签重叠前视）。
- **口径 B（树模型合成）**：Qlib `LGBModel`，在 `Train` 拟合、`Valid` 早停、`Test` 预测，固定默认超参以减少二次过拟合。
- **口径 C（增量 Alpha 检验）**：对比 `LGBModel(Alpha158 + AutoFactors)` 与 `LGBModel(Alpha158)`，并输出 Gain / SHAP 特征重要性中自研因子的排名与占比。

#### 3. 等预算消融实验矩阵（`configs/ablations/`）

各实验组严格控制相同的 `Valid` 集候选因子评估预算 $B$（默认 $B = 50$，可在 `configs/evolution.yaml` 统一设定）：

| 实验代号 | `use_idea_rag` | `use_remediation_rag` | `use_6d_diagnosis` | `max_iter_per_seed` | 搜索结构 | 验证目标 |
| --- | :---: | :---: | :---: | :---: | --- | --- |
| `Alpha158` | — | — | — | — | 开源基线 | 标准日频量价因子库基准 |
| `w/o RAG` | `False` | `False` | `True` | 4 | 迭代进化（上限 $B$） | 书籍双库 RAG 对收益、多样性、原创度（`max_corr_alpha158`）与可解释性的边际影响 |
| `w/o Evolution` | `True` | `False` | `False` | 1 | $B$ 个独立种子单步采样 | 迭代修正闭环相较于同预算单步采样的增益 |
| `w/o Diagnosis` | `True` | `False` | `False`（仅裸 IC/Sharpe） | 4 | 迭代进化（上限 $B$） | 6 维定量诊断 + 方法论库相较于粗指标迭代的增益 |
| `Full System` | `True` | `True` | `True` | 4 | 迭代进化（上限 $B$） | 完整系统表现（含 `CSI500` 跨池迁移测试） |

#### 4. 评价指标体系（`Train / Valid / Test` 分段全报）

- **因子预测层**：`IC`、`ICIR`、`RankIC`、`RankICIR`、5/10 分组 Spearman 单调性、多空年化收益。
- **组合交易层**：年化收益率（ARR）、年化超额收益率（Excess ARR）、信息比率（IR）、夏普比率（Sharpe）、最大回撤（MDD）、超额最大回撤、卡玛比率（Calmar）、日均双边换手率（Turnover）。
- **统计稳健性与完整披露**：总评估因子数 $M$、入池率、淘汰/回滚数量、BH-FDR 校正后显著因子占比、Deflated Sharpe Ratio（DSR），以及极端行情子区间表现（如 2024 年初与 2024 年 9 月）。
- **原创度与 RAG 自由度诊断**（检验数据源是“启发”而非“束缚”）：
  - 与 `Alpha158` 的 `max_corr_alpha158` 分布（重点对比 `Full System` vs `w/o RAG`）；
  - 可解析引用公式的 `ast_dist_to_source` 分布；
  - 按 `derivation_type` 分组的候选占比、入池率与样本外 RankIC；
  - `Critic` 各类 `reject_reason_category` 占比（监控是否存在对合理外推的过度拦截）。

---

### 4.7 后端服务与前端看板

1. **后端接口（`backend/app/main.py`，FastAPI）**
   - `GET /api/experiments`：列出 `runs/` 下全部实验摘要与消融对比表。
   - `GET /api/experiments/{exp_id}/tree`：返回完整进化树节点与边（含 `ACCEPT` / `REFINE` / `REVERT` / `ABANDON` 状态）。
   - `GET /api/experiments/{exp_id}/nodes/{node_id}`：返回单节点详情（`derivation_type`、`source_claim` vs `creative_extension`、`Critic` 两层审查日志与驳回类别、RAG 原文与页码、`novelty_metrics`、代码与 unified `diff`、6 维诊断数据）。
   - `GET /api/experiments/{exp_id}/backtest`：返回三口径净值曲线、超额收益、回撤、换手、月度收益热力图及 `Train/Valid/Test` 区间标注。
   - `GET /api/rag/coverage/{exp_id}`：返回书目/章节覆盖度与入池率统计。
   - `POST /api/demo/run` + `GET /api/demo/stream/{task_id}`（SSE）：触发单个因子的轻量实时进化流（1–2 轮）。

2. **前端视图（`frontend/`，React + Vite + TypeScript + ECharts + React Flow）**
   - **Overview（消融总览）**：消融对比表、三段净值曲线、`CSI300` vs `CSI500` 泛化对比、原创度统计与 Token 消耗。
   - **Evolution Explorer（进化树谱系）**：交互式进化树；节点抽屉展示 `derivation_type`、可展开的书籍原文卡片（`KaTeX` 渲染）、自主推演说明、`Critic` 两层审查日志、代码 `diff` 与 `max_corr_alpha158`。
   - **Decay Diagnosis（6 维衰减诊断）**：滚动 IC、$T+1\sim 20$ 周期衰减柱状图、Regime 条件 IC 热力图、原始 vs 残差 IC 对比、分组净值与症状标签，支持双版本同屏对比。
   - **Live Demo（实时进化流）**：支持指定主题关键词触发单因子 SSE 流；当外部 API 超时或不可用时，可自动降级为读取历史 `events.jsonl` 的离线事件回放。

---

## 5. 目录结构与配置规范

```text
book-alpha/
├── README.md                     # 环境安装、数据准备、建库与复现说明
├── docs/
│   └── design.md                 # 本文档：系统架构与接口规范
├── pyproject.toml                # Python 依赖与打包配置
├── .env.example                  # API Key 环境变量模板（禁止提交真实密钥）
├── .gitignore                    # 忽略原始书籍 PDF、行情数据、向量索引与大体积运行产物
├── configs/
│   ├── base.yaml                 # 数据路径、股票池、日期切分、标签定义、随机种子
│   ├── llm.yaml                  # OpenAI 兼容端点、角色模型路由、超时与重试策略
│   ├── rag.yaml                  # 切片参数、双库路径、Embedding/Rerank、软标注混排配额、公式集降权
│   ├── evolution.yaml            # 探索配额、适应度权重、入池门控、评估预算 B、最大轮数 K
│   ├── backtest.yaml             # Qlib TopkDropout 参数、佣金/印花税/滑点、涨跌停规则
│   └── ablations/                # no_rag.yaml / no_evolution.yaml / no_diagnosis.yaml / full.yaml
├── src/bookalpha/
│   ├── data/                     # 数据加载、动态成分股、行业市值对齐、标签掩码与 Test 隔离锁
│   ├── rag/                      # PDF 解析封装、切片/机制卡片蒸馏、混合检索与 ReAct 工具
│   ├── sandbox/                  # quant_ops 算子库、AST 静态分析、动态截断/扰动校验、子进程执行器
│   ├── diagnostics/              # 6 维 IC 衰减诊断、症状标签分类、适应度、门控与原创度指标
│   ├── agents/                   # LangGraph 状态图、4 角色 Prompt/Schema、进化树与经验记忆
│   ├── backtest/                 # Qlib 封装、三口径合成、TopkDropout、BH-FDR/DSR 统计
│   └── utils/                    # LLM 路由客户端、Token/费用统计、结构化日志与代码 diff 工具
├── scripts/
│   ├── prepare_data.py           # 下载与构建 A 股 Qlib bin 数据集
│   ├── ingest_books.py           # 离线解析书籍 PDF、标注元数据并构建双库索引
│   ├── run_evolution.py          # 运行单组自主进化实验（支持 --resume 断点续跑）
│   ├── run_ablations.py          # 批量运行等预算消融实验
│   ├── evaluate_test.py          # 封存 Test 集单次评估（含 CSI500 跨池迁移）
│   └── export_report.py          # 导出 Markdown/LaTeX 表格与静态图表
├── backend/                      # FastAPI 服务（REST + SSE）
├── frontend/                     # React + Vite + TypeScript 前端应用
└── tests/                        # 单元测试（防未来函数、沙箱隔离、时间锁、RAG 软过滤混排）
```

> **配置冻结原则**：正式运行消融矩阵前须锁定 `configs/*.yaml` 与各角色 Prompt 版本，并在每次运行的 `runs/<exp_id>/config_snapshot.yaml` 中保存完整配置快照以保障可追溯性。

---

## 6. 模块职责与接口依赖

并行开发时使用[协作指南与 v1 交付契约](parallel-development.md)中的合成行情、双库工具和示例实验。Mock 不替代真实实验验收。

各模块以 4 个核心契约（`ChunkMetadata/KnowledgeCard`、`compute_factor`、`DiagnosisReport`、`EvolutionNode`）解耦，支持基于 Mock 数据并行开发与独立单测：

| 模块代号 | 对应路径 | 核心职责 | 上游依赖 / 关键输出 |
| --- | --- | --- | --- |
| **M1 数据与回测** | `data/`, `backtest/`, `prepare_data.py`, `evaluate_test.py` | 构建 `CSI300`/`CSI500` Qlib bin（含复权、动态成分股、行业/市值与历史交易状态）；实现标签掩码与 `Test` 隔离锁；提供三口径合成、Qlib 回测、`Alpha158` 基线与 BH-FDR/DSR 计算 | 输出标准化 `df`、标签序列与分段回测产物 |
| **M2 书籍双库 RAG** | `rag/`, `ingest_books.py` | 封装 PDF 公式级解析、语义切片、机制优先卡片蒸馏与 `transferability` 三档标注；实现混合检索、软标注混排、公式集降权与双库互通 ReAct 工具 | 输出 `ChunkMetadata` 索引与 3 个检索工具函数 |
| **M3 沙箱与衰减诊断** | `sandbox/`, `diagnostics/`, `tests/` | 维护 `quant_ops` 向量化算子库（含 `ts_beta`/加权均值）、子进程隔离执行器与双层防未来函数校验；实现 6 维 IC 衰减诊断、`max_corr_alpha158` 统计、适应度计算与入池门控 | 消费 `compute_factor` 与 M1 数据，输出 `DiagnosisReport` |
| **M4 Agent 编排与进化** | `agents/`, `utils/`, `run_evolution.py` | 构建 `LangGraph` 状态机、4 角色 Prompt 与两段式 Schema；实现两层解耦 `Critic`、探索配额、`Keep-or-Revert` 进化树、经验记忆、软性章节覆盖度与用量统计 | 编排 M2/M3，输出 `runs/<exp_id>/` JSONL 轨迹 |
| **M5 服务与可视化** | `backend/`, `frontend/` | 提供 REST/SSE 接口与 4 个前端视图，支持离线实验回放、进化树与双版本诊断对比、SSE 实时流及离线降级 | 消费 `runs/<exp_id>/` 产物与 M4 事件流 |
| **M6 实验与分析脚本** | `run_ablations.py`, `export_report.py` | 编排等预算消融与跨池迁移执行；汇总主表、极端行情子区间指标、`derivation_type` 原创度分析与图表导出 | 消费全部实验 `runs/`，输出 `reports/` |

---

## 7. 关键技术风险与缓解措施

| 风险项 | 潜在影响 | 缓解措施 |
| --- | --- | --- |
| **样本外衰减或未优于 `Alpha158`** | 在风格切换或极端流动性冲击下，小规模自研因子池可能表现偏弱 | 采用三口径齐报，全面评估独立收益、低换手/低相关性特征、叠加 `Alpha158` 后的增量贡献及消融组间差异，如实报告结果 |
| **`Valid` 集参数过拟合** | LLM 反复微调窗口或常数（如 `20 → 19`）刷高验证集指标 | `Diagnostician` / `Critic` 规则禁止纯常数微调；AST 校验拦截仅改动数字常量的版本；适应度中引入 `Train → Valid` 衰减惩罚与复杂度惩罚；统一预算 $B$ 并报告 BH-FDR / DSR |
| **RAG 公式锚定与照抄公开因子** | 模型直接复现 `Alpha101` 等已有公式，失去探索价值 | 默认展示去公式化机制卡片并降权纯公式清单；拆分 `source_claim` 与 `creative_extension`，`Critic` 拦截 1:1 懒惰复现；保留 20%–30% 无锚原创与 25%–30% 跨章杂交配额；持续监控 `max_corr_alpha158` 与 `ast_dist_to_source` |
| **PDF 公式解析错误或不可落地召回** | LaTeX 乱码误导公式推导，或召回缺字段段落导致代码报错 | 控制精选书目规模并对核心章节解析产物做人工抽检；使用 `transferability` 三档标注过滤 `non_transferable`，对 `proxyable` 段落要求显式论证代理变量映射 |
| **隐蔽未来函数与边界泄漏** | 因子或标签偷窥未来信息，导致回测指标失真 | 静态 AST + 动态截断/扰动双层校验；对主标签与所有辅助 horizon 标签施加 `VALID_END_DATE` 边界掩码；`FactorEvaluator(mode="evolution")` 禁止访问 `Test` 集 |
| **外部 API 限流、超时或费用波动** | 长实验中断、实时演示失败或预算超支 | 支持 `--resume` 断点续跑与指数退避重试；按角色分级路由模型并强制记录 `usage.json`；Web 看板默认离线读取 `runs/`，SSE 超时自动回退至事件回放 |
| **版权语料无法随库分发** | 外部复现者缺少完整书籍 PDF 难以验证流程 | 在 `README.md` 提供精确书目信息与公开 arXiv 论文链接，支持仅凭 1 篇公开论文配合 `--budget 3` 完成端到端最小冒烟复现 |

---

## 8. 验证与验收标准

按模块依赖顺序定义以下客观验收门控（不绑定具体日历排期）：

1. **基础契约与单元测试通过（`pytest tests/`）**
   - 恶意前视用例（含 `shift(-1)`、`bfill`、`rolling(center=True)`、全样本 `zscore`、`[::-1]` 及偷窥 $t+1$ 涨跌停状态）拦截率 100%。
   - 沙箱禁用导入、超时终止与健康度检查（低覆盖率、常数序列、`Inf`）用例全部通过。
   - `Test` 隔离锁与逐周期标签边界掩码测试通过（确认 `Valid` 末端辅助标签不引用 `Test` 行情）。
   - RAG 检索单元测试验证 `non_transferable` 过滤与 `direct / proxyable` 配额混排逻辑正确。
2. **基线回测对齐**
   - `Alpha158` 在 `CSI300` `Train / Valid` 上按 5 日远期开盘收益标签及统一费率配置跑通并落盘基准指标。
3. **RAG 语料抽检**
   - 人工抽检不少于 20 条代表性 query，核验公式解析完整性、机制卡片准确性、`transferability` 三档标注合理性及书名/页码引用正确性。
4. **端到端冒烟验证**
   - 以小预算（例如 `3 种子 × 3 轮 = 9` 次评估）跑通 `Full System`，确认 `evolution_tree.jsonl`、`events.jsonl`、`usage.json` 落盘完整；检查 `Critic` 各类 `reject_reason_category` 分布、`derivation_type` 分布、代码自修复成功率及回滚分支记录。
5. **等预算消融完成（仅 `Train + Valid`）**
   - 冻结全部配置与 Prompt 后，完成 4 组等预算消融实验；输出因子池指标、失败/回滚统计、API 消耗与原创度对比（`max_corr_alpha158` 与 `derivation_type` 分布）。
6. **封存测试集单次评估**
   - 运行 `scripts/evaluate_test.py` 一次性输出 `CSI300` 与 `CSI500` 的 `Train / Valid / Test` 完整三口径指标、极端行情子区间表现及 BH-FDR / DSR 统计；**评估完成后不再反向调整进化参数重刷 `Test`**。
7. **洁净环境复现检查**
   - 在新建虚拟环境中按 [README.md](../README.md) 步骤验证最小冒烟流程与 Web 离线看板可正常启动。

---

## 9. 参考资料与合规声明

### 9.1 参考论文与开源项目

- **R&D-Agent-Quant**: *A Multi-Agent Framework for Data-Centric Factors and Model Joint Optimization* (NeurIPS 2025)
- **AlphaAgent**: *LLM-Driven Alpha Mining with Regularized Exploration to Counteract Alpha Decay* (KDD 2025)
- **FinCon**: *A Synthesized LLM Multi-Agent System with Conceptual Verbal Reinforcement for Financial Decision Making* (NeurIPS 2024)
- **Qlib**: Microsoft AI-oriented Quantitative Investment Platform
- **AutoResearch**: Andrej Karpathy 提出的极简 `Keep-or-Revert` 自动化实验迭代范式

### 9.2 版权与数据合规

- 本仓库仅托管源代码、配置模板、文档与建库脚本，**不收录**任何受版权保护的书籍 PDF、商业研报原文、预构建语料向量索引或原始行情数据。
- 使用者应自行确认本地语料与行情数据源的合法授权与使用条款；引用书籍原文片段时须严格保留出处信息，仅限于学术研究与实验溯源用途。
