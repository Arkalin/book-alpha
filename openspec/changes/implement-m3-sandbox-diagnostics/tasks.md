# Tasks

## 1. 本地基线与 M3 测试数据

- [x] 1.1 创建 Python 3.11.x 本地虚拟环境并安装 `.[dev]`；用解释器版本、`ruff check .`、`mypy` 和 `python -m pytest -ra` 记录基线，环境文件不得进入变更。
- [x] 1.2 在 M3 测试目录构建独立的多证券/行业/长历史合成面板，覆盖 Train、Valid 和标签边界；用确定性种子、索引断言及可手算 forward returns 验证夹具，保留既有32日Mock不变。

## 2. quant_ops 算子与数值测试

- [x] 2.1 实现公共索引、对齐、数值和参数验证；用重复/乱序/错位索引、bool窗口、非有限值及输出索引不变测试验收，并在模块docstring说明规则。
- [x] 2.2 实现 delay、delta、mean、std、rank、zscore；用手算窗口、零延迟、ties、warmup、NaN、常数与交错证券测试验收。
- [x] 2.3 实现 corr、cov、beta 和 OLS residual；用已知线性关系、样本方差及退化解释变量测试验收。
- [x] 2.4 实现 skew、kurt、max、min、argmax；用已知样本矩、样本不足和并列极值测试验收。
- [x] 2.5 实现 linear decay、EMA 和 frac_diff；用递归/权重手算值、断续缺失、d=0及未来追加不变性测试验收。
- [x] 2.6 实现横截面 rank、zscore、demean、MAD clipping 及行业 rank/demean；用跨日期/行业隔离、单例与MAD=0测试验收。
- [x] 2.7 实现普通/行业 weighted mean 和 neutralize/resid；用权重归一化、负/零/缺失权重、暴露移除及秩亏设计测试验收。
- [x] 2.8 为28个算子补齐本地docstring及因果前缀不变性测试；运行 `python -m pytest tests/sandbox tests/contracts/test_operators.py -ra` 并确认导出签名未变。

## 3. 静态代码审查与 AST 指标

- [x] 3.1 实现入口/顶层语法、导入与调用能力白名单和代码/树规模上限；用合法SPREAD/SCALED及顶层副作用、默认参数副作用、动态import、I/O/反射/函数别名绕过测试验收。
- [x] 3.2 实现分组来源检查、period/window常量推断和静态防前视；用负/未知periods、bfill、centered、反向切片、全局及NumPy归约测试验收，合法quant_ops应通过。
- [x] 3.3 实现节点数、深度、常量数、父版结构距离及constant-only检测；用相同代码、数值微调、结构变化和不可解析源公式测试验收，报告JSON往返不丢字段。
- [x] 3.4 在ast_checker模块docstring记录支持语法和拒绝原因；运行 `python -m pytest tests/sandbox/test_ast_checker.py -ra` 验证每类拒绝均有可操作信息。

## 4. 受限 worker 与资源回收

- [x] 4.1 实现受控JSON输入/输出协议、13列私有输入与metadata清理；测试辅助列/attrs/密钥不可见、父对象不变、非primitive值及畸形返回拒绝，不使用worker可控pickle。
- [x] 4.2 实现隔离解释器worker、受限builtins及精确import hook；测试科学计算与quant_ops导入成功、未批准能力被拒绝，生成代码不在父进程执行。
- [x] 4.3 实现统一wall deadline、Linux资源限制、macOS RSS监督及不支持平台的明确失败；用受控小fixture测试超时、内存失败、限制设置失败和正确的平台能力报告。
- [x] 4.4 实现所有退出路径的进程组/IPC/临时目录回收和有界错误输出；测试异常、崩溃、协议错误与超时后立即运行合法因子仍成功，并在runner docstring说明平台限制。

## 5. 动态防前视、warmup 与健康检查

- [x] 5.1 实现静态可证明的历史需求推断及有界warmup；用嵌套窗口、delay、未知表达式、全NaN和短面板测试验收，不以任意输出缺失推断豁免。
- [x] 5.2 实现确定性抽样、split_date验证、full/truncation/perturbation三次受限运行；用合法因果函数和受信任测试注入的隐蔽lookahead验证 `rtol=0`、布尔扰动、首个异常日期及空比较失败。
- [x] 5.3 实现独立health checker及runner完整索引输出；测试非Series、错位/重排、bool/complex/object、Inf、低coverage、常数和正常warmup，检查报告字段与实际成熟区域一致。
- [x] 5.4 接通 `execute_factor_in_sandbox` 和公开动态检查入口；用生产API验证合法成功、各阶段失败无信号、直接动态入口仍受限、全部阶段共享超时，并补齐API docstring。

## 6. 六维诊断与报告

- [x] 6.1 实现输入对齐、EVOLUTION-only、Train/Valid分段及逐周期标签掩码；测试Test/间隙日期、缺失horizon、边界非空label、失败sandbox和不足主标签样本均按规范处理。
- [x] 6.2 实现每日IC/RankIC、非年化ICIR、年度与滚动斜率、保留率及双split方向规则；用已知排序、零方差、短样本、双负与符号分歧测试验收，原始Train统计不受Valid标签扰动影响。
- [x] 6.3 实现horizon曲线、AR1与半衰期、因果panel market proxy和状态切片；测试历史prefix不变、阈值无未来信息、缺样本省略/null及summary的proxy说明。
- [x] 6.4 实现因果风格暴露、同日中性化残差IC及行业贡献；用纯size/industry信号、秩亏、缺暴露、残差数值噪声和短样本测试验收。
- [x] 6.5 实现Top-N换手、按次日开盘对齐的一日收益诊断、费用和可交易IC；用手算持仓/费用、费用单调性、无next-open flags、稀疏label及T+1近似声明测试验收。
- [x] 6.6 实现分布矩、IC差、5/10分组单调性及多空贡献；用ties、组数不足、已知单调序列和short-only样本测试验收。
- [x] 6.7 整合 `DiagnosisReport` 与public diagnose/evaluate接口，在模块docstring记录ICIR、proxy、交易近似及缺失策略；验证所有必填数值有限、可空字段准确、报告JSON往返及重复评估一致。

## 7. 原创度统计、症状与入池判断

- [x] 7.1 实现Valid池内/Alpha158最大平均绝对相关性与稳定ID选择；测试复制/反向因子、空池、非空但不可比池、缺失Alpha158和高Alpha158相关不独立拒绝。
- [x] 7.2 实现15类症状及稳定去重顺序；用配置阈值两侧和恰好相等、缺失指标逐项测试，验证不引入未配置调参项。
- [x] 7.3 实现fitness分解和全部gate条件及失败原因；用手算总分、门槛等值、符号不一致、非正多头、未知冗余、缺失/不完整sandbox证据测试验收。
- [x] 7.4 接通诊断、novelty、fitness与gate，补齐公开辅助函数docstring；运行 `python -m pytest tests/diagnostics -ra` 并验证完整报告下游可反序列化。

## 8. 集成与交付验证

- [x] 8.1 用合成Train/Valid数据运行真实M3的合法及违规因子流程，验证失败无信号、成功报告可供M4消费，并运行 `python -m pytest tests/contracts tests/test_mock_pipeline.py -ra` 保证固定Mock契约未被更改。
- [x] 8.2 在Python3.11的dev及dev,backend环境执行 `ruff check .`、`mypy`、`python -m pytest -ra` 和 `git diff --check`；记录实际结果及平台能力，不以文档校验替代实现测试。
- [x] 8.3 完成Linux正式资源限制与macOS本地监督的集成验收；若某平台不可用，明确记录未验证项并保留为未完成任务，不声称跨平台已通过。
- [x] 8.4 运行 `openspec validate implement-m3-sandbox-diagnostics --strict --no-interactive`，逐项核对规范与实现，生成范围/验证/限制的交付说明并检查差异只含M3及其OpenSpec产物。

## 9. PR #6 review 修复

- [x] 9.1 校验pct_change位置/关键字fill_method，拒绝反向和未知填充；用切分点之后及前200日之外的缺价前视反例验证静态阻断。
- [x] 9.2 用明确的二元运算白名单拒绝全样本MatMult；验证动态切分点之后与采样窗口外的点积泄漏反例。
- [x] 9.3 日期键只有原始键或保值copy可证明同日分组，变换后降级；用跨日合并和by/level混用测试验证。
- [x] 9.4 为父进程静态分析加工作量上限和共享deadline；用小AST高展开量、已过期预算及完整执行入口验证有界失败。
- [x] 9.5 健康检查拒绝溢出的每日标准差并返回有限字段；用极大有限输入验证失败报告可JSON往返。
- [x] 9.6 将交易费用与标签可用性分开处理；缺失持仓收益时保留换手，但净收益置不可用并说明，覆盖首日和中途缺失及真实零收益。
- [x] 9.7 引入兼容旧记录的结构化诊断证据，缺少残差证据时不触发STYLE_BETA_DRIFT且不入池；移除门控对英文文案的依赖，并验证JSON往返。
- [x] 9.8 拼接前逐个校验额外暴露索引，共用残差和自由度判断的样本/矩阵逻辑；验证缺行、逆序、无穷暴露及秩亏输入。
- [x] 9.9 在macOS dev及Linux dev,backend环境运行全部检查，逐条对照8项review及两条建议，更新变更规范、验收说明和PR修复记录。

## Workflow follow-up

- 将具体变更和验证结果呈现给用户；commit、push和创建PR按用户后续明确指示执行。
- 在实现与项目评审完成后再按OpenSpec归档流程同步主规范，归档不计作实现任务。
