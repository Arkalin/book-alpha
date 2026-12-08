# Proposal

## Why

当前仓库已完成项目骨架、共享契约（`bookalpha.schemas`）与离线 Mock 替换体系，但 M4 自主进化核心（`agents/`、`utils/` 与 `scripts/run_evolution.py`）仍全部为 `NotImplementedError` 占位，无法驱动 `Researcher → Critic → Coder → Sandbox → Diagnostics → Diagnostician` 的端到端因子进化闭环、执行 4 组等预算消融实验或支持断点续跑。依据 `docs/parallel-development.md` 的并行开发边界，现在需要完成 M4 模块的完整架构设计与任务拆解，使 M4 可先基于 `bookalpha.testing` 替身独立跑通全链路与单元测试，并在 M1–M3 合入后无缝对接真实数据、双库 RAG、沙箱与 6 维诊断引擎。

## What Changes

- 实现 `src/bookalpha/utils/` 工具层：
  - `utils/llm.py`：基于 `openai` Python SDK 封装按角色路由的 `RoleLLMClient`（延迟导入重依赖），内置 `tenacity` 指数退避重试、有界 ReAct tool-calling 循环，以及面向任意 OpenAI 兼容端点的 JSON 提取、Pydantic 校验与 schema 报错自纠正重试。
  - `utils/usage.py`：精确记录与持久化各角色 `requests`、`retries`、`input_tokens`、`output_tokens`，`estimated_cost_usd` 仅在显式传参时累加（默认 `0.0`，不内置硬编码模型单价表）。
  - `utils/diff.py` 与 `utils/logging.py`：提供基于 `difflib.unified_diff` 的代码差异工具与结构化日志配置（控制台 + 可选日志文件）。
- 将 `src/bookalpha/agents/prompts.py` 升级为 `src/bookalpha/agents/prompts/` 包（保持 `bookalpha.agents.prompts:get_role_prompt` 导入路径与签名不变），按 `v1/*.md` 拆分维护 `researcher`、`critic`、`coder`、`diagnostician` 四个中文主指令 + 英文 Schema/算子/枚举名的版本化 Prompt 模板。
- 实现 `src/bookalpha/agents/memory.py`：完成 `evolution_tree.jsonl`、`experience_memory.jsonl`、`events.jsonl`、`chapter_coverage.json`、`manifest.json` 的原子化读写与加载，以及面向 `Researcher` / `Diagnostician` 的规则化经验检索与软性章节覆盖度聚合。
- 实现 `src/bookalpha/agents/graph.py`：
  - `build_evolution_graph(config, ...)` 构建**单种子生命周期 LangGraph `StateGraph`**，便于 M5 Live Demo SSE 直接复用。
  - `run_evolution_loop(config, *, exp_id, resume=False)` 保持与 `testing.demo.run_evolution_loop` 严格一致的公共签名，作为外层驱动负责预算 `budget` 循环、确定性探索配额调度、两层解耦 `Critic` 审查（预取原文）、`Coder` 沙箱自修复、确定性入池门控与 `Keep-or-Revert` 分叉回滚、4 组消融实验信息/工具隔离、细粒度阶段与终态 `EventRecord` 输出、LLM 重试耗尽/连续无评估进度熔断及节点级 `--resume` 断点续跑（通过沙箱重跑已入池节点重建 `pool_factors`）。
- 实现 `scripts/run_evolution.py`：支持 `--config`、`--budget`、`--exp-id`、`--resume`、自动加载 `.env` 与日志初始化。
- 新增 `tests/agents/` 与 `tests/utils/` 单元测试和离线全链路测试（通过 monkeypatch / 依赖注入接入 `bookalpha.testing` 替身与确定性伪 LLM 客户端），覆盖 4 组消融、驳回/自修复落盘、Keep-or-Revert、事件流、熔断停机与 `--resume` 恢复。

**Non-Goals / 范围外**
- 不修改 `src/bookalpha/schemas/`、`src/bookalpha/config.py`、`pyproject.toml` 或 `configs/llm.yaml` / `configs/evolution.yaml` 的公共字段契约（严格遵守零公共契约破坏原则）。
- 不实现 M1（行情/回测）、M2（PDF 解析与真实检索）、M3（真实沙箱与 6 维计算）、M5（FastAPI/React 看板）或 M6（`run_ablations.py` / `export_report.py`）；生产代码不得导入 `bookalpha.testing` 或在服务异常时自动回退 Mock。
- 不修改 `docs/design.md` 与 `README.md`。

## Capabilities

### New Capabilities
- `agent-runtime`: 角色化 OpenAI 兼容 LLM 客户端封装（重试、有界 ReAct 工具调用、结构化 Pydantic JSON 解析与纠错）、Token/请求精确计量、代码 unified diff、日志配置及 `agents/prompts/v1/*.md` 版本化 Prompt 模板加载，且维持模块导入期零重依赖。
- `evolution-orchestration`: 单种子 LangGraph 4 角色状态机与外层等预算进化驱动循环（含确定性探索配额、Critic 原文预取与双层审查、Critic/Sandbox 中间失败独立节点落盘、确定性门控与 Keep-or-Revert 分叉回滚、4 组消融隔离、`run_evolution.py` CLI 入口及故障停机/熔断机制）。
- `evolution-memory-and-resume`: `runs/<exp_id>/` 产物持久化（进化树、经验记忆、章节覆盖度、细粒度与终态事件流、Manifest 检查点游标）、规则化经验回注与软性覆盖度提示，以及支持配置校验、沙箱重算 `pool_factors` 与未终结种子续跑的节点级 `--resume` 恢复能力。

### Modified Capabilities
（无；现有 `project-scaffold`、`experiment-config`、`core-contracts` 规范约束保持不变，M4 实现严格遵守全部已冻结契约与签名。）

## Impact

- **修改/新增代码**：
  - `src/bookalpha/utils/{llm.py,usage.py,diff.py,logging.py}`
  - `src/bookalpha/agents/prompts/{__init__.py,v1/{researcher,critic,coder,diagnostician}.md}`（替换原单文件 `prompts.py`）
  - `src/bookalpha/agents/{memory.py,graph.py}` 及必要的内部子模块（如 `roles.py`、`state.py`、`services.py`）
  - `scripts/run_evolution.py`
  - `tests/agents/**`、`tests/utils/**`
- **依赖影响**：完全复用 `pyproject.toml` 既有的 `[project.optional-dependencies].agents`（`langgraph`、`langchain-core`、`openai`、`httpx`、`tenacity`），不新增第三方依赖；且保持 `tests/contracts/test_entrypoints.py` 的导入零重依赖断言通过。
- **下游协作面**：
  - M5 可直接复用单种子 `StateGraph` 与事件回调接口驱动 `POST /api/demo/run` + SSE，且读取的 `runs/<exp_id>/` 文件格式完全兼容 v1 契约。
  - M6 可直接通过 `run_evolution_loop` 或 `scripts/run_evolution.py` 调度 4 组等预算消融与 `--resume` 续跑。
