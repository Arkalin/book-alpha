# BookAlpha Dashboard / 全栈可视化看板（M5）

基于 **Vite + React + TypeScript + Tailwind CSS + ECharts + React Flow + KaTeX** 构建，对接 `backend/app/main.py`（FastAPI REST + SSE），支持浅色学术报告风与深色量化终端风一键切换。

## 四个核心视图

- **Overview（消融总览）**：消融矩阵与跨池（CSI300 / CSI500）回测对比表、Train/Valid/Test 三段净值/回撤/换手曲线、月度超额收益热力图、`derivation_type` 原创度与 Critic 驳回统计、章节覆盖度与角色 Token 消耗；显式标注并隔离 `is_mock=true` 合成实验。
- **Evolution Explorer（进化树谱系）**：基于 React Flow + Dagre 的交互式进化树（支持纵/横向布局切换、按 Seed/状态/探索类型筛选、虚线标注 `Keep-or-Revert` 回滚链、双节点勾选一键跳转对比）；右侧抽屉分栏呈现假设与书籍原文引用（KaTeX 渲染）、Critic 两层解耦审查、代码与行内/分栏 Diff 及沙箱体检。
- **Decay Diagnosis（6 维衰减诊断）**：完整可视化时序、$T+1\sim 20$ 周期、市场状态分域、行业/风格残差、换手成本侵蚀、分布与多空不对称 6 个维度 + 15 种症状标签 + 7 项入池门控 + 复合适应度拆解，支持任意双版本同屏对比。
- **Live Demo（实时进化流）**：通过 `POST /api/demo/run` 与 `GET /api/demo/stream/{task_id}`（SSE）实时推进状态机与节点卡片；当实时 M4 服务或 LLM API 未就绪时，自动降级为读取历史 `events.jsonl` 的离线事件回放并明确标注。

回放只选择已完成且事件日志完整的实验。日志中的 `run_status` 记录历史执行状态（包括恢复前的中断）；客户端以单独的 `demo_complete` SSE 事件判断本次演示是否结束。

## 本地启动

### 1. 启动后端（推荐先用官方合成样例验证）

```sh
# 指向 tests/fixtures/runs 直接预览官方合成样例（或指向实际 runs/ 目录）
# Linux / macOS:
BOOKALPHA_RUNS_DIR=tests/fixtures/runs uvicorn backend.app.main:app --reload --port 8000

# Windows PowerShell:
$env:BOOKALPHA_RUNS_DIR = "tests/fixtures/runs"
uvicorn backend.app.main:app --reload --port 8000
```

### 2. 安装并启动前端

```sh
cd frontend
npm install
npm run dev
```

开发服务器默认运行在 `http://localhost:5173`，通过 Vite 代理转发 `/api` 与 `/health` 至 `http://127.0.0.1:8000`（可通过 `VITE_API_PROXY_TARGET` 覆盖）。

### 3. 类型检查与生产构建

```sh
cd frontend
npm run typecheck
npm run build
```
