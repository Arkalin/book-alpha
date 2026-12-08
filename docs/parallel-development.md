# BookAlpha 并行开发指南

六个模块可以从同一份合成实验开始。先在仓库根目录使用 Python 3.11.x 创建并激活虚拟环境，然后执行：

```sh
python -m pip install -e ".[dev]"
python -m pytest tests/contracts tests/test_mock_pipeline.py -ra
python -m bookalpha.testing.demo --runs-dir runs --exp-id demo
```

最后一步新建 `runs/demo/`，不覆盖已有目录。换一个 `--exp-id` 即可保留多次运行。只想开发看板或报告时，可直接读取 [tests/fixtures/runs/demo](../tests/fixtures/runs/demo/)，无需运行生成器。所有路径均相对仓库根目录。

**示例不是实证结果。** 它使用合成价格、虚构文献、固定诊断和曲线，不加载 Test、不执行输入代码、不联网、不读密钥。它演示数据传递，不验证沙箱安全、策略收益、检索质量或真实断点续跑。正式统计必须排除 `is_mock=true` 的实验。生产模块不得导入 `bookalpha.testing` 或在服务失败时自动改用 Mock。

## 各模块从哪里开始

| 模块 | 独立维护范围 | 不等上游即可验证的工作 |
| --- | --- | --- |
| M1 | `data/`、`backtest/`、`prepare_data.py`、`evaluate_test.py` | 用合成行情校验索引、标签边界、Alpha158 对齐和回测输出；真实回测另装 `.[dev,backtest]` |
| M2 | `rag/`、`ingest_books.py` | 用 `testing.rag.chunks()` 及三种工具响应检查可迁移性、引用和视图；按需装 `rag`、`parse` |
| M3 | `sandbox/`、`diagnostics/` | 用 `testing.market` 和 `testing.factors` 中的合法、前视示例验证沙箱及诊断；不依赖 Qlib |
| M4 | `agents/`、`utils/`、`run_evolution.py` | 用替身走通检索、沙箱、诊断、决策和记忆；图运行时另装 `agents` |
| M5 | `backend/`、`frontend/` | 直接读示例树、曲线及 SSE 帧；装 `.[dev,backend]` 运行 `tests/contracts/test_web.py` |
| M6 | `run_ablations.py`、`export_report.py`、报告模板 | [运行实验与导出报告](m6-experiments.md)，用示例验证预算、入池率、原创度与分段指标 |

表中的 Python 包在 `src/bookalpha/` 下，脚本在 `scripts/` 下。每个模块维护自己的 `tests/<模块名>/`，共用测试只验证交接条件。真实数据、书籍、索引、密钥、实验和导出结果留在本地。

## 如何替换上游

[testing](../src/bookalpha/testing/) 中的替身保留生产函数的名称、参数、默认值和返回类型。[签名测试](../tests/contracts/test_services.py)同时检查双方。示例：

```python
from bookalpha.config import load_experiment_config
from bookalpha.schemas import SplitMode
from bookalpha.testing import factors, market, rag

cfg = load_experiment_config("configs/ablations/full.yaml", {"evolution.budget": 2})
frame = market.load_market_data(cfg.base)
features = market.load_alpha158(cfg.base)
labels = market.compute_forward_returns(frame, horizons=cfg.base.labels.diagnostic_horizons)
idea = rag.search_alpha_ideas("reversal")[0]
signal, sandbox = factors.execute_factor_in_sandbox(factors.SPREAD, frame)
assert signal is not None and sandbox.passed
report = factors.FactorEvaluator(cfg, mode=SplitMode.EVOLUTION).evaluate(
    signal, frame, labels, factor_id="spread", sandbox_report=sandbox,
    alpha158_factors={name: features[name] for name in features},
)
assert not report.gate.passed  # 第一个候选需修正；改用 SCALED 后通过
```

在测试中替换**调用方查找函数的位置**，不修改源码或全局配置。例如待 M2 完成后，只把示例中的一个工具换为真实实现，其余服务仍离线：

```python
from bookalpha.rag import tools
from bookalpha.testing import demo

def test_with_real_search(monkeypatch, tmp_path):
    monkeypatch.setattr(demo.rag, "search_alpha_ideas", tools.search_alpha_ideas)
    # 真检索与上下文须指向同一索引；此测试仅在具备 M2 资源时运行。
    monkeypatch.setattr(demo.rag, "get_chapter_context", tools.get_chapter_context)
    demo.build_demo(tmp_path)
```

M4 创建实验服务时，把已解析的配置传入同一个检索器。嵌入与精排使用快照中的模型设置。启用 RAG 的正式实验把双库的索引版本记录在 `runs/<exp_id>/rag_index_version.json`；搜索、原文回查和恢复都使用同一版。重建可以发布新索引，但保留旧实验引用的 `versions/<version>/hybrid.zip`。未记录版本的老实验仍可回放已有产物，无法保证原版原文，也不能继续消耗预算；用 `ingest_books.py` 建立版本化索引后启动新实验。禁用 RAG 和注入替身不需要索引。独立脚本仍可直接调用 `bookalpha.rag.tools` 读取当前索引。

```python
from bookalpha.agents.services import EvolutionServices
from bookalpha.rag import HybridRetriever

retrieval = HybridRetriever(config.rag, config.llm)
services = EvolutionServices(
    search_alpha_ideas=retrieval.search_alpha_ideas,
    search_remediation=retrieval.search_remediation,
    get_chapter_context=retrieval.get_chapter_context,
)
```

反向替换时，在业务测试中将被测模块引用的 `load_market_data` 等指向 `testing.market` 对应函数。M4 的替身 `demo.run_evolution_loop(cfg, exp_id="trial")` 只接受新建的 `full`、预算 2 实验，不模拟其他消融组或恢复。M3 的替身只识别 `SPREAD`、`SCALED` 和 `LOOKAHEAD`，其他代码返回失败，不调用 `exec`。

演示固定为 `leak` 沙箱失败、`spread` 需修正、`scaled` 入池。替换服务后若决策不符，生成器会在创建实验目录前报错。配置快照记录实际的 `--runs-dir`。回放按节点顺序核对门控、决策、累计评估数及起止事件，不接受残缺的事件流。

## v1 交付契约

以 [schemas](../src/bookalpha/schemas/) 为字段定义，以 [端到端测试](../tests/test_mock_pipeline.py) 为跨文件示例。Pydantic 对象在 JSON 边界使用 `model_dump(mode="json")` 或 `model_dump_json()`，读取用 `model_validate_json()`，不要把 Python 枚举或日期直接交给普通 JSON 编码器。

- **M1 → M3/M4**：行情索引为唯一且升序的 `(datetime, instrument)`，因子仅能看到 `AVAILABLE_FIELDS` 的 13 列。相同参数的 `load_alpha158` 返回同索引、158 个唯一特征列。模拟列名不代表真实 Qlib 特征。标签为 `dict[int, Series]`，第 h 期使用同一证券的 `open[t+h+1]/open[t+1]-1`。按 Train、Valid 分开计算，每段最后 h+1 个交易日置空；合成面板也携带分段边界。生产进化路径不得加载 Test。
- **M2 → M4**：两个搜索工具均返回 `list[RetrievalResult]`；默认机制卡片不带原文，`raw_chunk` 必须带原文。`get_chapter_context` 返回 `ChapterContext`，通过 `chunk_id` 关联原文。Mock 只模拟过滤和结构，不做语义排序。
- **M3 → M4**：沙箱返回 `(Series | None, SandboxReport)`。失败不诊断、不扣评估预算；成功将同索引信号、标签和特征映射传给 `FactorEvaluator.evaluate`。每次获得 Valid 定量反馈，`evaluated` 加一，不能按节点数或 API 次数计费。
- **M4/M1 → M5/M6**：目录为 `runs/<exp_id>/`。JSONL 每行一条对象，按写入顺序回放；节点以 `node_id` 关联，边由 `parent_id → node_id` 生成，`base_node_id` 表示修正基准而非另一条父边。

| 产物 | 类型与约定 |
| --- | --- |
| `manifest.json` | `RunManifest`，记录版本、组名、Mock 标志、预算、已评估数与状态。先持久化节点和事件，再更新 `last_event_id` 和 `resume_from_node_id`；完成后清空恢复节点。 |
| `config_snapshot.yaml` | 经配置加载器解析的完整快照，只保留环境变量名。 |
| `evolution_tree.jsonl`、`experience_memory.jsonl` | 分别为 `EvolutionNode` 和 `ExperienceEntry`。保留失败分支，诊断可为空。 |
| `chapter_coverage.json`、`usage.json` | `ChapterCoverage`、`UsageSummary`；离线示例没有模型请求。 |
| `events.jsonl` | `EventRecord`；`run_status` 对应 `RunPayload`，`node_status` 对应 `NodePayload`，`gate_evaluated` 对应 `GatePayload`，后两类必须有节点 ID。 |
| `backtest/<universe>_<synthesis_mode>.json` | 每个股票池和合成方式一份 `BacktestSummary`。有序 `daily` 含分段、交易日、净值、基准、单日超额收益、非正回撤、换手。比率用小数，示例每段净值从 1 起算，未评估 Test 时 `test=null`。 |

M5、M6 可直接试读：

```python
from pathlib import Path
from bookalpha.testing.replay import DemoRun

run = DemoRun.load(Path("tests/fixtures/runs/demo"))
print([(node.node_id, node.status.value) for node in run.nodes])
print([(b.synthesis_mode.value, b.valid.rank_ic) for b in run.backtests])
print(next(run.sse()))
```

[REST 路径](design.md#47-后端服务与前端看板)的 v1 成功响应约定：实验列表为 `RunManifest[]`，树为 `{nodes: EvolutionNode[], edges: {source: string, target: string}[]}`，节点详情为 `EvolutionNode`，回测为 `BacktestSummary[]`，覆盖为 `ChapterCoverage`。单次演示返回 `{task_id: string}`。SSE 的 `id`、`event`、`data` 分别是事件 ID、事件类型、完整单行事件 JSON，以空行分隔。当前提供离线回放而非正式 HTTP 服务。

## 公共文件与合并规则

1. 从同一个基线切分支，例如 `codex/m3-sandbox`。在 PR 写明模块、变更接口、受影响的消费者和验证命令。不要把其他模块的实现或格式化混入本分支。
2. 各模块维护自己的配置域及对应测试。M1 维护 base/backtest，M2 维护 rag，M4 维护 llm/evolution，M6 维护 ablations。修改 `config.py`、`pyproject.toml`、CI、根 README 和共享测试入口前，由项目统筹者协调，按需单独合并公共变更。
3. Schema 由生产方提议，消费方共同确认。先改契约、生产签名、替身和测试，再迁移实现。新增可选字段优先保留默认值；不兼容改动同步升级版本并提供旧产物处理说明。不要为通过检查删除失败样例或把占位行为写成断言。
4. 更新共享样例时先在新目录生成，对比后仅替换 `tests/fixtures/runs/demo/` 下经检查的合成文件。禁止复制真实 `runs/`。每个 PR 运行以下检查：

```sh
ruff check .
mypy
python -m pytest -ra
git diff --check
```

[CI](../.github/workflows/ci.yml) 在 push 和 PR 上使用 Python 3.11 分别验证 `dev` 与 `dev,backend` 两组依赖。前者允许跳过 FastAPI，后者强制导入应用。CI 不需要私密变量或行情。正式联调另验真实数据隔离、业务性能、HTTP 行为和消融结果。
