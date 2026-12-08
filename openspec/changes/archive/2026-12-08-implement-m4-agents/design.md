# Design

## Context

`book-alpha` 已通过骨架变更冻结了共享契约（`bookalpha.schemas`）、分域/消融配置加载器（`bookalpha.config`）、模块公共入口签名（`tests/contracts/test_entrypoints.py`、`tests/contracts/test_services.py`）以及面向并行开发的离线替身（`bookalpha.testing`）。当前 M1（行情/回测）、M2（双库 RAG）、M3（沙箱/6 维诊断）均尚未合入真实实现，M4 的变更动机与范围见 [proposal.md](proposal.md)。

本设计需同时满足以下仓库级硬约束：
1. **严格签名兼容**：`bookalpha.agents.graph.run_evolution_loop` 必须与 `bookalpha.testing.demo.run_evolution_loop` 保持完全一致的签名 `(config: ExperimentConfig, *, exp_id: str, resume: bool = False) -> Path`；`build_evolution_graph`、`memory.*`、`prompts.get_role_prompt`、`utils.*` 与 `scripts/run_evolution.py` 的既有公共入口保持兼容。
2. **模块导入期零重依赖**：`tests/contracts/test_entrypoints.py` 强制校验导入 `bookalpha.agents.*` 与 `bookalpha.utils.*` 时不得加载 `langgraph`、`langchain_core`、`openai`、`httpx`、`tenacity`。
3. **生产纯净性**：生产模块严禁导入 `bookalpha.testing`，且在真实上游或外部 API 异常时不得静默降级为 Mock；进化链路严禁接触 `SplitMode.TEST`。
4. **不修改公共契约**：不改动 `schemas/`、`config.py`、`pyproject.toml` 与现有配置字段定义。

## Goals / Non-Goals

**Goals:**
- 构建可独立验证、并在 M1–M3 就绪后零改动接入的 M4 自主因子进化核心（`agents/`、`utils/`、`scripts/run_evolution.py`）。
- 精确实现 4 角色协作（`Researcher` / 两层解耦 `Critic` / `Coder` / `Diagnostician`）、4 组等预算消融隔离、确定性门控与 Keep-or-Revert 分叉进化树、全量失败/驳回审计落盘与节点级 `--resume`。
- 提供单种子图与实时事件回调切面，使 M5 的 `POST /api/demo/run` + SSE 能够直接复用单种子进化流。

**Non-Goals:**
- 不设计或修改 M1–M3 内部算法、M5 HTTP/SSE 路由或前端视图、M6 消融批跑与报告导出逻辑。
- 不引入新的第三方包（如 `langchain-openai`）或额外的外部数据库/Checkpointer 存储（`runs/<exp_id>/` JSON/JSONL + `manifest.json` 即为唯一持久化真相源）。
- 不在代码中维护随时间漂移的硬编码模型定价表。

## Decisions

### 1. 分层架构：单种子 LangGraph `StateGraph` + 外层实验 Driver

**选定方案**：将**单种子生命周期**建模为 LangGraph `StateGraph`（由 `build_evolution_graph` 构建），将跨种子的预算控制（`evaluated < budget`）、探索配额调度、因子池状态（`pool_factors: dict[str, pd.Series]`）、章节覆盖度、经验记忆管理、全局 `start`/`finish` 事件以及 `--resume` 断点恢复放在外层 `run_evolution_loop` 驱动器中。

```mermaid
flowchart TD
    Driver["Outer Driver: run_evolution_loop (budget / quotas / pool / resume / circuit breaker)"]
    Driver -->|"Dispatch seed + SeedContext"| Graph

    subgraph Graph["Single-Seed LangGraph StateGraph (build_evolution_graph)"]
        Entry{Resume mid-seed?}
        Entry -->|"No (iter=0)"| Res["researcher_node (ReAct RAG / first_principles)"]
        Entry -->|"Yes (iter>=1)"| Diag["diagnostician_node (ReAct RAG / masked coarse view)"]
        Res --> Critic["critic_node (pre-fetch raw chunks + 2-layer review)"]
        Critic -->|"REJECT & retry <= max (iter=0)"| Res
        Critic -->|"REJECT & retry <= max (iter>=1)"| Diag
        Critic -->|"REJECT & exhausted"| EndSeed(["END (ABANDONED)"])
        Critic -->|"APPROVE"| Coder["coder_node (compute_factor + quant_ops)"]
        Coder --> Sandbox["sandbox_node (execute_factor_in_sandbox)"]
        Sandbox -->|"FAIL & retry <= max"| Coder
        Sandbox -->|"FAIL & exhausted"| EndSeed2(["END (SANDBOX_FAILED)"])
        Sandbox -->|"PASS"| Eval["evaluate_node (FactorEvaluator + Gate + Keep-or-Revert)"]
        Eval -->|"gate.passed == True"| EndAcc(["END (ACCEPTED)"])
        Eval -->|"max_iter or budget reached"| EndAbn(["END (ABANDONED)"])
        Eval -->|"gate.passed == False & can refine"| Diag
        Diag -->|"decision == ABANDON"| EndAbn
        Diag -->|"decision == REFINE"| Critic
    end

    Graph -->|"Accepted signal / updated nodes & counters"| Driver
```

**理由**：
- 避免将 `budget=50` 的数百步循环全部塞进单一 LangGraph 状态图触发递归上限或序列化巨大的 `pd.DataFrame`/`pd.Series`；
- M5 的单因子轻量实时流（`POST /api/demo/run`）可直接复用单种子图并注入 `on_event` 回调；
- `--resume` 完全依托既有的 `runs/<exp_id>/` JSONL + `manifest.json`，无需维护第二套 SQLite Checkpointer 状态。

**备选方案**：
- *整场实验单一大图 + LangGraph Checkpointer*：会引入与 `manifest.json` 双写一致性问题，且不便于 M5 单因子复用。
- *双层嵌套 Subgraph*：外层循环本身是确定性控制逻辑，强行图化只增加复杂度和调试成本。

### 2. LLM 调用层：`openai` SDK 封装 `RoleLLMClient` + 有界 ReAct + Pydantic 自纠正

**选定方案**：
- `utils/llm.py` 中的 `create_llm_client(config: LLMConfig, *, role: str)` 校验角色合法性与对应环境变量（缺失时抛出明确 `ValueError`），返回封装了 `openai.OpenAI`（延迟导入）的 `RoleLLMClient`。
- **网络重试**：在调用期延迟导入 `tenacity`，针对超时、连接错误、429 限流与 5xx 服务端错误执行指数退避重试（上限取 `RoleConfig.max_retries`），并把实际重试次数回传给 `UsageSummary`。
- **有界 ReAct 工具循环**：基于标准 OpenAI Chat Completions `tools` / `tool_calls` 协议实现受控循环（默认单角色单次调用工具轮数上限 `max_tool_rounds=5`），把 `search_alpha_ideas`、`search_remediation`、`get_chapter_context` 按角色与消融开关动态注册为 JSON Schema 工具；到达上限后停止暴露工具并要求输出最终结果。
- **结构化输出与容错**：不强制依赖网关的 `strict: true` `json_schema`（兼容 DeepSeek / Qwen / SiliconFlow / OpenRouter / OpenAI），通过 system/user prompt 声明严格 JSON 契约，收到回复后执行「直接 JSON 解析 → 剥离 markdown code fence → 首尾大括号提取 → `Model.model_validate`」管线；若解析或 Pydantic 校验失败，将结构化错误信息回喂模型执行有界纠正重试（默认最多 2 次），仍失败则抛出明确异常。
- **代码输出**：`Coder` 允许返回 `python` 代码块或纯源码，由提取器剥离围栏并校验包含 `def compute_factor(` 定义后再送入沙箱。

**备选方案**：
- *仅使用 `beta.chat.completions.parse`（strict json_schema）*：大量 OpenAI 兼容网关不支持或禁止同时携带 `tools` 与 `response_format`。
- *引入 `langchain-openai`*：需修改 `pyproject.toml` 新增依赖并破坏极简 SDK 封装。

### 3. 外部服务解耦与内部模块组织

**选定方案**：在 `src/bookalpha/agents/` 内部拆分清晰子模块，同时保持对外导出不变：
- `src/bookalpha/agents/services.py`：定义 `EvolutionServices` dataclass（承载 `load_market_data`、`load_alpha158`、`compute_forward_returns`、`search_alpha_ideas`、`search_remediation`、`get_chapter_context`、`execute_factor_in_sandbox`、`evaluator_factory`、`llm_client_factory`），默认指向真实 `bookalpha.{data,rag,sandbox,diagnostics,utils}` 模块函数（按调用查找而非强绑定副本，确保 `monkeypatch` 替换调用方或真实模块均生效）。
- `src/bookalpha/agents/state.py`：定义单种子 `SeedGraphState`（TypedDict）与只读 `RuntimeContext`（持有 `df`、`labels`、`alpha158_factors`、`pool_factors`、`run_dir`、事件发射器、用量追踪器等不可序列化运行对象，通过闭包/节点绑定传入图，不放进图状态字典）。
- `src/bookalpha/agents/roles.py`：封装 4 角色的上下文拼装、工具注册、消融视图脱敏与结构化输出调用。
- `src/bookalpha/agents/prompts/`：由原单文件 `prompts.py` 转为包目录（`__init__.py` 导出 `get_role_prompt(role: str, *, version: str = "v1") -> str`，通过 `importlib.resources.files` 读取同包下 `v1/{researcher,critic,coder,diagnostician}.md`）。Prompt 采用**中文主指令 + 英文 Schema/算子/枚举名**，并在 `coder.md` 中完整内嵌 `AVAILABLE_FIELDS`（13 列）与 28 个 `quant_ops` 签名说明。
- `src/bookalpha/agents/memory.py`：实现持久化原语、原子写入、经验排序回注与软性章节覆盖度聚合。
- `src/bookalpha/agents/graph.py`：实现 `build_evolution_graph(config, *, services=None, on_event=None)`（兼容仅传 `config`）与精确签名的 `run_evolution_loop(config: ExperimentConfig, *, exp_id: str, resume: bool = False) -> Path`。

### 4. 探索配额调度与 Critic 原文确定性预取

**选定方案**：
- **确定性探索配额**：当 `use_idea_rag=True` 时，基于 `config.base.random_seed` 与 `exploration_quotas`（`single_source` / `cross_synthesis` / `first_principles`）使用确定性分层轮转（按种子序号 `seed_index` 通过最小赤字法或固定种子分段洗牌分配），使小预算（如 `budget=9`）与正式预算（`budget=50`）均严格贴近配额，且 `--resume` 按 `seed_index` 可完全复现原计划。
- **Critic 原文确定性预取**：进入 `critic_node` 前，状态机对提案（`HypothesisSpec` 或 `RevisionPlan`）中的每一条 `SourceClaim` 确定性调用 `get_chapter_context(claim.chunk_id, window=1, include_raw_formula=True)`：
  - 若存在无法查到的 `chunk_id`（调用抛出异常或返回空），直接拦截并生成 `CriticReview(decision=REJECT, reject_reason_category=CITATION_HALLUCINATION, ...)`，避免幻觉引用蒙混过关；
  - 其余全部原文片段直接拼入 `Critic` Prompt，确保 `Critic` 必做第 1 层忠实度核查且仅需单次非工具 LLM 调用（降低延迟与成本）。
- **Critic 驳回回退路由**：`iter == 0` 驳回且 `critic_retry < max_critic_retries` 时回退 `researcher_node`；`iter >= 1`（审查 `RevisionPlan`）驳回且未超重试上限时回退 `diagnostician_node`，修复原状态简图中未区分初次提案与修正方案回退目标的歧义。

### 5. 进化树全量审计落盘与 Keep-or-Revert 分叉语义

**选定方案**：
- **节点 ID 约定**：采用确定性可读 ID（如 `s{seed_num:03d}_i{iteration}_c{critic_try}_r{coder_try}` 或省略默认值简化为清晰唯一编号），确保同一 run 内全局唯一、`--resume` 后不撞号。
- **中间失败独立落盘**：
  - Critic 每次 `REJECT` 均作为独立 `EvolutionNode` 写入 `evolution_tree.jsonl`：未达 `max_critic_retries` 时 `status=NodeStatus.REJECTED`，耗尽重试后终态节点记为 `status=NodeStatus.ABANDONED`（保留 `critic_review` 与 `reject_reason_category`），均挂在当前轮次相同的 `parent_id` 下；
  - Coder 每次沙箱校验失败均作为独立 `EvolutionNode` 写入 `evolution_tree.jsonl`（`status=NodeStatus.SANDBOX_FAILED`，保留 `code`、`code_diff` 与 `sandbox_report`，`diagnosis=None`，**不递增 `evaluated`**），挂在当前轮次相同的 `parent_id` 下；耗尽 `max_coder_retries` 后终止当前种子。
- **确定性入池门控**：
  - `diagnosis.gate.passed == True`：状态机直接将节点置为 `action=AgentDecision.ACCEPT, status=NodeStatus.ACCEPTED`，把 `(signal * diagnosis.signal_sign).rename(node.node_id)` 加入 `pool_factors`，写入经验记忆并结束该种子，**不再额外调用 `Diagnostician`**；
  - `diagnosis.gate.passed == False`：若已达 `iteration >= max_iter_per_seed - 1` 或 `evaluated >= budget`，直接置为 `action=AgentDecision.ABANDON, status=NodeStatus.ABANDONED` 并结束种子；否则严禁 `Diagnostician` 输出 `ACCEPT`（若 LLM 违规输出 `ACCEPT`，视为无效决策强制降级为 `ABANDON` 或报错重试）。
- **确定性 Keep-or-Revert 分叉**：
  - 每次诊断完成（且未入池）后，比较 `current_node.fitness_score` 与同种子历史最优已评估节点 `best_node.fitness_score`：
    - 若 `iteration > 0` 且 `current_node.fitness_score < best_node.fitness_score`：确定性将 `current_node.status` 置为 `NodeStatus.REVERTED`，强制锁定下一轮修正基准 `base_node = best_node`，记录 `pending_reverted_from = current_node.node_id`，并在 `Diagnostician` 上下文中显式展示 `best_node`（代码+诊断）与 `current_node`（劣变 diff 与 fitness 降幅）；
    - 否则：更新 `best_node = current_node`、`base_node = current_node`、`pending_reverted_from = None`；
  - 若 `Diagnostician` 决定 `REFINE`：若未触发 Revert 则当前节点 `status=REFINED, action=REFINE`；若已触发 Revert 则当前节点保持 `status=REVERTED, action=REFINE`；下一轮新节点挂在 `parent_id = base_node.node_id`、`base_node_id = base_node.node_id`、`reverted_from = pending_reverted_from`，其 `code_diff` 与沙箱 `parent_code` 均以 `base_node.code` 为基准。这样在前端按 `parent_id -> node_id` 渲染时，劣变节点自然成为最优节点下的分叉死胡同，形成真正的进化树。

### 6. 4 组消融实验精确隔离矩阵

| 消融组 | `Researcher` 工具与派生类型 | `Critic` 审查范围 | `Diagnostician` 上下文视图与工具 | `experience_memory` |
| --- | --- | --- | --- | --- |
| `full` | `search_alpha_ideas`（默认 `mechanism_card`）+ 可选 `search_remediation`；按 `exploration_quotas` 调度 | 第 1 层原文忠实度 + 第 2 层逻辑/反照抄/防窥探 | 完整 6 维诊断 + `decay_symptoms` + `search_remediation` + 跨库 `search_alpha_ideas` | 完整读写回注 |
| `no_rag` | 禁用全部 RAG 工具；强制 `derivation_type="first_principles"`、`source_claim=[]` | 跳过第 1 层原文核查；执行第 2 层逻辑/合规/防微调审查 | 完整 6 维诊断 + `decay_symptoms`；禁用全部 RAG 工具；强制 `first_principles` | 完整读写回注 |
| `no_evolution` | 同 `full`（`max_iter_per_seed=1`） | 同 `full` | **不调用**（`gate.passed` → `ACCEPTED`，否则 `ABANDONED`） | 仅记录终态摘要（可选供后续种子去重/避坑） |
| `no_diagnosis` | 同 `full`（初始提案仍用灵感库 RAG） | 同 `full`（含修正阶段防纯参数微调） | 仅见粗指标（Train/Valid `ic`/`rank_ic`/`rank_icir`、`net_sharpe`、`fitness_score`、`gate.passed`），**隐藏 6 维细分指标、`decay_symptoms` 与细粒度症状原因**；**禁用全部 RAG 工具**（含 `search_remediation` 与 `search_alpha_ideas`）；保留 Keep-or-Revert | 脱敏回注（隐藏 `decay_symptoms` 字段，仅保留 `factor_family`/`revision_type`/`delta_fitness`/`lesson`） |

> 注：所有消融组均由 M3 完整计算并落盘 `EvolutionNode.diagnosis`（完整 `DiagnosisReport`），仅在组装 `Diagnostician` Prompt 与工具列表时实施视图隔离，确保 M6 汇总报表指标完全可比。

### 7. 事件流、原子落盘、节点级 `--resume` 与故障熔断

**选定方案**：
- **细粒度 + 终态事件流**：严格使用 `EventRecord` 的 3 种 `event_type`（`run_status`、`node_status`、`gate_evaluated`）：
  - 运行级：`stage="start"` (`running`)、`stage="finish"` (`completed` / `paused` / `failed`)；
  - 节点中间态（`event_type="node_status"`，`role` 标明当前角色）：`stage="hypothesis"` (`PENDING`)、`stage="critic_review"` (`APPROVED`/`REJECTED`)、`stage="coding"` (`APPROVED`)、`stage="sandbox"` (`SANDBOX_FAILED`/`APPROVED`)、`stage="revision_plan"` (`REFINED`/`REVERTED`)；
  - 诊断与决策：`stage="diagnosing"` (`gate_evaluated`)、`stage="decision"` (`node_status`，在节点写入 `evolution_tree.jsonl` 之后触发）。
- **持久化先后顺序**：严格执行「追加 JSONL（`evolution_tree.jsonl` / `experience_memory.jsonl` / `events.jsonl` 并 `flush`）→ 原子覆写 `chapter_coverage.json` / `usage.json`（临时文件 + `os.replace`）→ 原子覆写 `manifest.json`（推进 `last_event_id` 与 `resume_from_node_id`）」；完成时清空 `resume_from_node_id=None`。
- **节点级 `--resume`**：
  1. 校验 `runs/<exp_id>/manifest.json` 与 `config_snapshot.yaml` 存在；核对 `ablation_name`、`splits`、`random_seed` 一致且 `config.evolution.budget >= manifest.evaluated`；若已 `completed` 且 `evaluated >= budget` 则幂等直接返回；
  2. 加载 `evolution_tree.jsonl`、`experience_memory.jsonl`、`chapter_coverage.json`、`usage.json`、`events.jsonl`（恢复单调递增的 `event_seq`、`seed_index`、`evaluated` 与各分支 `best_node`）；
  3. 对所有 `status == NodeStatus.ACCEPTED` 的历史节点，通过沙箱重跑其 `code` 并乘以 `diagnosis.signal_sign` 重建 `pool_factors`（不向 `runs/<exp_id>/` 新增非契约二进制缓存目录）；
  4. 若 `manifest.resume_from_node_id` 指向某未终结种子（该节点为 `REFINED` 或 `REVERTED` 且 `iteration < max_iter_per_seed - 1`），重构该种子分支上下文并从 `diagnostician_node` 续跑下一轮修正；否则直接从下一个 `seed_index` 启动新种子。
- **精确用量与故障快速停机**：
  - `utils/usage.py` 不内置模型价格表，精确累加 `requests`、`retries`、`input_tokens`、`output_tokens`，`estimated_cost_usd` 仅累加显式传入值（默认 `0.0`）；
  - 当任意 LLM 请求在 `max_retries` 后仍失败，或连续 `5` 个种子均未推进 `evaluated`（熔断器，防 Critic/Sandbox 死循环烧 Token）时，立即落盘 `usage.json`、`chapter_coverage.json`、`finish` (`failed`) 事件与 `manifest.json`（`status="failed"`，保留 `resume_from_node_id`）并抛出异常退出；捕获 `KeyboardInterrupt` 时同理落盘 `status="paused"` 后退出。

## Risks / Trade-offs

- **[`prompts.py` 转为 `prompts/` 包导致非 `.py` 模板打包遗漏]** → 通过 `importlib.resources.files("bookalpha.agents.prompts")` 加载 `v1/*.md`，并在任务验收中核验 `hatchling` wheel 构建产物包含 `v1/*.md` 且 `tests/contracts/test_entrypoints.py` 全部通过。
- **[部分 OpenAI 兼容端点不遵循标准 `tool_calls` 或在 JSON 外包裹说明文字]** → 在 `RoleLLMClient` 中实现多层 JSON 提取（直接解析 / code fence 剥离 / 括号匹配）+ Pydantic 报错回喂纠正，并在单测覆盖脏响应与畸形输出分支。
- **[`no_diagnosis` 模式下 `gate.reasons` 可能间接泄露 6 维诊断原因（如样式残差或换手）]** → 在 `no_diagnosis` 提示构造器中只向 `Diagnostician` 传入粗指标与 `gate.passed` 布尔结果，不透传细粒度 `gate.reasons` 或 `decay_symptoms`。
- **[`--resume` 沙箱重算历史 `ACCEPTED` 因子耗费启动时间]** → `budget=50` 下入池因子通常为 5–15 个，单次重算耗时数秒，完全可接受；同时确保与 `runs/<exp_id>/` v1 目录契约 100% 一致，若历史已入池代码在恢复环境异常则立即失败并报错，避免静默丢失池相关性校验。
- **[M1–M3 尚未实现导致无法立刻运行真实全量实验]** → M4 所有业务测试通过依赖注入与 `monkeypatch` 接入 `bookalpha.testing.{market,rag,factors}` 及确定性伪 LLM 客户端完整验证全部状态转移与边界条件；生产代码保持零 `bookalpha.testing` 导入。

## Migration Plan

1. 将 `src/bookalpha/agents/prompts.py` 迁移为 `src/bookalpha/agents/prompts/__init__.py` + `v1/{researcher,critic,coder,diagnostician}.md`（保持 `bookalpha.agents.prompts:get_role_prompt` 公共导入路径不变）。
2. 按自底向上顺序实现 `utils/` → `agents/prompts/` → `agents/memory.py` → `agents/{services,state,roles,graph}.py` → `scripts/run_evolution.py`。
3. 全量运行既有契约测试（`tests/contracts/`、`tests/test_mock_pipeline.py`）与新增 M4 单测（`tests/utils/`、`tests/agents/`），以及 `ruff check .`、`mypy`、`git diff --check`。
4. 若需回滚，本变更仅局限于 M4 自有模块与 `tests/{utils,agents}/`，无跨模块 schema 或配置迁移破坏。
