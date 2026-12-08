# Proposal

## Why

M3 已有共享 Schema、28 个算子签名和离线替身，但生产沙箱及诊断函数均未实现，M4 无法获得真实的因子执行结果与定量修正依据。本变更实现可独立离线验收的 M3，使合法因子可运行、违规因子有可追溯的失败报告，并生成真实计算的六维诊断。

## What Changes

- 实现 18 个时序算子和 10 个横截面算子，明确分组、窗口、缺失值、加权、退化输入和索引保持规则。
- 实现 AST 静态检查、代码复杂度及结构差异统计，拒绝前视、未授权能力和仅修改数值常量的版本。
- 在受限子进程中执行因子，实施超时和内存控制；执行截断/未来扰动一致性及输出健康检查，返回现有 `SandboxReport`。
- 实现 Train/Valid 六维 IC 诊断、15 类症状、池内/Alpha158 相关性、复合适应度及入池门控，返回现有 `DiagnosisReport`。
- 根据 PR #6 review，为 `DiagnosisReport` 增加可选的结构化证据字段；区分指标不可估计与实测为零，门控和症状不再读取展示文案。
- 新增 M3 数值、安全、资源限制、防泄漏及集成测试；使用合成行情独立验收，不依赖 Qlib、RAG、LLM API 或真实 Test 数据。

## Capabilities

### New Capabilities

- `quant-operators`: 因果时序与横截面数值算子及其边界语义。
- `factor-sandbox`: 因子代码静态审查、受限执行、动态防前视和输出健康检查。
- `factor-diagnostics`: 六维因子诊断、症状、原创度代理统计、适应度和入池判断。

### Modified Capabilities

- `core-contracts`: 在诊断报告中增加可选 `DiagnosticEvidence`；旧 JSON 仍可读取，但缺少证据的记录不能重新判为入池。公共函数签名保持不变。

## Impact

- 主要修改 `src/bookalpha/sandbox/`、`src/bookalpha/diagnostics/`，新增 `tests/sandbox/` 与 `tests/diagnostics/`。
- 消费方为 M4，数据/标签提供方为 M1，序列化产物由 M5/M6 读取；现有公共函数参数、返回类型、配置字段、Mock 和共享样例不变。
- 共享 Schema 仅增加可选证据字段及其导出模型；下游如需对旧报告重新做门控，应重新执行诊断获取证据。
- 仅使用 Python 3.11 标准库与现有 NumPy/Pandas/SciPy 核心依赖。工具安装与本地环境不进入项目提交。
- Linux 为正式资源隔离验收环境；macOS 提供受监督的本地研究运行，具体差异和失败策略写入设计。Python 子进程限制不宣称构成恶意多租户代码的强安全边界。
- 成本/净收益为 M3 的确定性诊断估计，正式 Qlib 撮合与 T+1 验证仍属于 M1。缺少必要辅助数据时明确记录不可计算，禁止伪造为已完成的真实回测。
- 不实现其他模块、不访问 Test、不启动全站服务、不调整共享配置/门槛、不自动提交、推送或创建 PR。
