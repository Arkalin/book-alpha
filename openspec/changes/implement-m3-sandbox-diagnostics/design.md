# Design

## Context

动机见 [proposal.md](proposal.md)。基线为 `1963f14`，M3 的生产函数均为显式占位；共享报告已覆盖诊断所需字段，`testing.market` 提供 6 只股票、每段 32 天的短样本，`testing.factors` 只识别固定字符串且从不执行代码。

现有规范只约束接口与序列化，没有确定窗口统计、诊断边界或进程实现。详细行为分别见 `specs/quant-operators/spec.md`、`specs/factor-sandbox/spec.md`、`specs/factor-diagnostics/spec.md`。本设计适用于安全、跨模块和统计口径复杂性，因此保留独立设计文档。

## Goals / Non-Goals

**Goals:** 维持公共签名和旧报告可读性；用可手算样本和因果不变量验证数值；所有生成代码只在受监督进程运行；报告真实计算结果与结构化缺失证据。

**Non-Goals:** 不提供多租户强安全执行；不替代 M1 的 Qlib 交易模拟；不增加真实数据或密钥依赖；不以阈值调参替代验收；不修改 M4 的预算/回滚决策或其他模块的生产实现。

## Decisions

### 1. 模块和依赖边界

- `sandbox/quant_ops.py` 保留全部导出函数，必要时拆出私有索引/数值辅助模块。
- `sandbox/ast_checker.py` 做静态分析，`sandbox/runner.py` 负责父进程编排；私有 worker 模块承载受限执行。
- `diagnostics/engine.py` 保留公共 API，可将数值指标、状态、组合诊断拆为 `diagnostics/` 内私有模块。
- 新测试放入 `tests/sandbox/` 与 `tests/diagnostics/`，生产代码不导入 `bookalpha.testing`。
- 使用标准库与已有核心依赖；配置、CI 和 Mock 保持不变。共享 Schema 仅增加 PR review 要求的可选诊断证据，不引入沙箱或回测依赖。

### 2. 算子的数值约定

共同规则：要求唯一、升序的二层索引，所有输入精确对齐；按证券做时序运算、按日期做横截面运算，最后恢复原索引；数值输入中的非有限值按缺失处理。非法窗口、负延迟、负权重和不匹配输入显式报错。正窗口为非布尔整数。

| 算子类别 | 选定语义 |
| --- | --- |
| delay/delta | 按证券移位；`d=0` 分别为恒等与有效位置的零；负 d 禁止 |
| mean/std/cov/corr | 完整有限窗口，std/cov 使用 `ddof=1`；退化分母为 NaN |
| rank/zscore | 时序 rank 为末值的平均名次除以窗口长；时序 z-score 使用样本 std；横截面 z-score 使用总体 std |
| beta/OLS residual | 窗口内带截距拟合 `y = a + b*x`；beta 是 b，残差为窗口末值 `y-(a+b*x)`；退化 x 方差为 NaN |
| skew/kurt | 无偏样本偏度/超额峰度，样本不足 3/4 时为 NaN；常数窗口为 NaN |
| decay linear | 最旧至最新权重为 `1..window`，完整窗口归一化 |
| EMA | `alpha=2/(window+1)`，递归 `adjust=False`，每个连续有限片段重新初始化；前 window-1 个观测为预热 |
| max/min/argmax | 完整窗口；argmax 从最旧端以 0 开始计位置，并列取最近出现者 |
| frac_diff | `w0=1; wk=-w[k-1]*(d-k+1)/k`，`sum(wk*x[t-k])`；d 为有限非负实数，d=0 恒等；其他 d 使用完整有限窗口 |
| cross rank/demean | 同日有限值平均名次百分位/减均值；单值 rank=1，demean=0 |
| weighted mean | 同日或同日同行业的有效 `(s,w)` 对；负权重报错，零总权重为 NaN；结果广播到有效输入行 |
| winsorize MAD | 同日 median ± `n*1.4826*MAD`；n 为有限正数，MAD=0 保留有限原值 |
| neutralize/resid | 同日带截距最小二乘；行业哑变量、log 市值及可选暴露；秩亏用最小范数解，缺失行不回填 |

选择明确窗口和缺失策略，而非直接继承不同 Pandas API 的隐含默认值。回归对有效自由度不足的日期不生成有意义的残差 IC；零残差输出可以保留，但不能把零方差误算成信号。

额外暴露在拼接前逐列检查索引唯一、升序且与信号完全一致，避免 concat 自动对齐掩盖输入错误。诊断与算子共用有限样本筛选、含截距/行业的设计矩阵和最小二乘秩；诊断另要求至少2个残差自由度。

### 3. AST 采用能力白名单

只接受一个 `compute_factor(df)` 入口及经过检查的数值辅助逻辑；顶层仅允许已批准 import 和无装饰器函数定义，不执行任意顶层语句、默认参数表达式或装饰器。支持算术、比较、条件表达式、局部赋值、受限数据索引和明确列出的科学计算调用；拒绝反射、类定义、生成器、动态调用、属性写入和未知语法能力。

导入仅接受设计文档已有的 `numpy`、`pandas`、`scipy.stats`、`math`、`bookalpha.sandbox.quant_ops` 及其受控别名。对模块成员和 Series/DataFrame 方法分别列调用白名单；不能因为模块允许导入就允许 `read_*`、`to_*`、`load`、`save`、`eval`、`query`、`ctypeslib`、`io`、`lib` 等任意成员。拒绝所有私有/dunder 属性、`getattr`、`setattr`、`vars`、`globals`、`locals`、动态 import 和函数别名逃逸；方法不能先取出再间接调用。传给 `apply`/`transform` 的函数必须是可检查的受限 lambda 或已批准算子，不接受任意回调对象。

`.shift/.diff/.pct_change` 的 periods 必须是静态可证明非负的整数表达式；`.rolling` 的 window 需正整数，center 必须静态为 false。拒绝 bfill/backfill、反向切片、全时间面板聚合；同日横截面分组或按证券的因果 rolling/expanding 可用。若无法证明运算的分组来源，宁可拒绝并建议改用 `quant_ops`。NumPy 原始数组的跨行移位、翻转和全样本归约不在初版白名单中。

`pct_change` 的位置或关键字 `fill_method` 仅接受字面量 None/ffill/pad。二元运算使用明确白名单，拒绝 `@` 全面板归约。日期键只有原始取值或保值 copy 能证明同日分组，where、astype 等变换后不能作为该证明；拒绝同时指定 by 映射和非空 level。

静态分析最多执行20000步，独立时间上限1秒，并取执行入口剩余 deadline 的较小值；辅助函数展开同样计步，防止小 AST 引起指数级父进程工作。

补充复核规则：数据索引仅允许按字面量选择13个特征列，禁止Series/Index的行、位置或日期标量提取；条件计算使用保留索引的 `where`/`mask`。禁止对整个面板做 `in`/`not in` 可用性判断，禁止 `float`/`int`/标量math从面板提取标量，`isin`/`replace` 的匹配值必须为标量常量或其列表。这样静态审查也覆盖动态样本之外的条件分支；抽样动态校验本身不构成对任意代码的因果性证明。

复杂度：用完整语法树节点数、根为深度 1 的最大深度、非布尔数值常量个数计量。与父版的距离使用去除位置元数据后的确定性树结构比较；另外对数值常量占位后的树做完全相等检查，至少有一个数值变化才标记 constant-only。相同代码不误判为“仅改常量”。源公式只接受调用方已提供的可解析 Python 表达式/AST 文本，不把 LaTeX 强行解析；无法解析时 `ast_dist_to_source=null`。

为保护父进程的静态分析阶段，源码长度先限制为64 KiB；解析后限制为10000个节点和100层深度。父版和源公式同样受限，超限、解析递归错误或资源错误产生失败报告，而不进入执行。

相比禁止少数危险名字的黑名单，能力白名单减少科学计算库内部 I/O 入口造成的绕过；不声称证明所有 Python/原生扩展均不可逃逸。对未知语法返回可操作的拒绝原因，交给 Coder 重写。

### 4. 子进程协议和资源控制

父进程不 `exec` 用户代码。使用虚拟环境中的 Python 3.11 隔离解释器启动私有 worker，参数为列表且 `shell=False`，`start_new_session=True`；给定独立临时工作目录和最小环境白名单，固定 BLAS 线程数并移除全部继承密钥。trusted worker 完成受控模块加载后，在受限 globals/builtins 中执行代码；仅由 trusted import hook 响应已审查的静态导入。

输入先验证 primitive 值、索引与字段，深拷贝 `AVAILABLE_FIELDS`，清空 attrs。父子通信使用有长度上限的 JSON/数值数据协议，禁止反序列化 worker 可控制的 pickle。返回值在 worker 和父进程双重检查类型、长度、索引；输出日志/错误截断。模块对象不允许被生成代码改写，执行后无对象回流父进程。

- 一次执行请求的 wall deadline 从入口开始计，覆盖静态检查、所有 worker 启动、动态三次运行、完整因子执行和回收；各 worker 只使用剩余预算，不把 30 秒变成每阶段 30 秒。
- Linux：设置 CPU、地址空间、文件大小和 core dump 限制，另监督 RSS；资源设置失败即停止执行。内存默认 2048 MiB，解释器和科学库占用也计入预算。
- macOS：CPU/文件限制加父进程 RSS 采样监督，使用系统进程信息按内存阈值终止 worker；不把 RSS 监督描述为内核硬内存隔离。监督不可用时失败，不默认放行。RSS 采样会有短暂超限窗口，因此仅用于本地研究。
- Windows：初版不执行生成代码，返回明确 unsupported-platform；数值算子和诊断本身保持可移植。需要 Windows 执行时另行设计 Job Objects/容器，不默默忽略限制。
- 超时/超内存/崩溃/协议错误都终止并等待 worker，清理进程组、管道和临时文件；不会遗留后台进程，也不会返回部分成功。

选择无 shell 的 disposable interpreter，避免在主进程执行和更改全局环境；不引入 Docker 部署依赖。Python 的资源 API 平台能力不同，见 [resource 官方文档](https://docs.python.org/3.11/library/resource.html)；子进程的环境与回收语义见 [subprocess 官方文档](https://docs.python.org/3.11/library/subprocess.html)。

### 5. 动态校验和健康检查

公开 `run_dynamic_leakage_check` 同样先做静态审查并使用受限 worker。固定排序选证券、连续日期子样本和内部固定 RNG seed，选择有真实前后观测的中间日期；显式 split_date 必须合法。分别在新 worker 运行 full、truncated、perturbed；未来数值乘以确定性随机正倍数，布尔交易状态逐位翻转；行业字符串保留原值。对 prefix 使用 `allclose(atol=config, rtol=0, equal_nan=True)`，至少包含一个有限比较且覆盖可评估证券。

默认最多 30 证券、200 日期；若静态可推断的 warmup 需要更多历史，只额外添加所需的历史上下文，并在报告记录实际日期数。无法形成成熟 prefix 时返回 insufficient-history，不以全 NaN 等同判定通过。首个异常日期与可计算的 max_abs_diff 落盘；仅缺失模式变化时差值可为 null。

`check_output_health` 对传入完整区域做原始检查，不猜测 warmup。runner 可根据已验证的静态 trailing 调用计算每条表达式的历史需求：嵌套相加，分支取最大，delay 加 d，rolling 加 window-1；不能静态确定则不豁免。按证券排除该已证明的初始 warmup，要求每个被纳入评估的证券仍有成熟观测，完整输出索引不变。

类型仅接受实数整数/浮点 Series，转 float64；bool/complex/object 均拒绝。任何 Inf 失败，覆盖率为成熟区域有限行占比；每个至少有 2 个有限证券的成熟日期检查 std，大于配置下限才合格，没有可评估日期则失败。错误分为 AST、execution、resource、dynamic、health，填入现有报告字段。

即使输入全为有限值，也先检查可评估日期的标准差是否溢出，再计算最小值；溢出返回失败和有限占位值，保证失败报告仍能 JSON 往返。

### 6. 诊断的数据边界和缺失策略

`FactorEvaluator` 初版只支持 `EVOLUTION`，因为现有 `DiagnosisReport` 必须同时包含 Train/Valid；其他模式立即报错。Test 日期出现则拒绝，Train/Valid 外或间隙日期同样拒绝，不先计算再过滤。信号、所有标签、池因子与 Alpha158 必须精确对齐；数据源加载仍属于 M1。

每个 split、证券、horizon 独立屏蔽最后 h+1 个可用交易观测，并屏蔽跨 split 的标签。需要所有配置 horizons；主周期在两个 split 均需至少两个可计算 IC 日期，否则请求失败。短周期缺样本只省略对应字典项并解释；可空字段使用 null。不可空的辅助 ICIR 在零标准差时置 0 并记录不可估计原因，门控不能凭这个占位通过；所有报告值必须可通过 `allow_inf_nan=False`。

只基于所传有限 paired 数据计算相关系数，至少 3 个有效横截面样本且两边非常数。每日 Pearson/Spearman 相关再等权按日期平均；RankICIR 为每日 RankIC 均值/样本 std，不年化。滚动 60/120 日先生成完整窗口 IC 均值，再对其与交易日序号做 OLS 斜率，样本不足 null。保留率为 Valid/Train，Train 分母绝对值小于配置 epsilon 时 null。

方向规则按项目设计：Train、Valid 均负且各自绝对 RankIC 达到 `gate.min_valid_rank_ic` 时统一翻转一次，重算方向敏感指标；正负分歧从不翻转。原始、未定向的Train统计和状态标注不依赖Valid标签；统一定向后的Train报告会随合法翻转一起改变符号，不把它当作“训练指标完全不变”的反事实测试。

### 7. 六维指标的计算口径

1. **时序：** 上述年度/滚动/保留率/符号一致性；年度不足数据不制造 IC。
2. **周期：** 每个 h 的 RankIC/ICIR；信号 AR(1) 为证券内相邻交易观测的 lag-one 相关系数等权均值，至少三对有效值。`0 < rho < 1` 时 `half_life=-log(2)/log(rho)`，其他情况 null。
3. **状态：** 当前接口没有显式 CSI300 指数。使用同日有效 `market_cap` 加权股票收盘收益作 market proxy，滚动20日收益 `>0/<0/==0` 分 bull/bear/sideways；20日波动与此前60个有效波动值的中位数比较，高于为 high，否则 low；当日总成交额与此前20日均额比较分放/缩量。所有阈值只看历史，预热日期无状态；不使用全 Valid 中位数。summary 明示是 panel proxy，正式 CSI300 切片留待 M1 提供独立契约。
4. **风格：** 20日 close 收益波动、20日 turnover 均值、20日 close 动量与 log 市值（非正市值剔除）、行业虚拟变量。按日期回归取残差，计算残差 IC/ICIR；风格暴露为日截面相关的时间均值；行业贡献为该行业每日 IC 的均值绝对值在各行业绝对值总和中的占比，零总和时留空并解释。
5. **换手/成本：** 信号每日 Top-N（从 `base.universe.primary` 对应策略读取 topk）等权持仓，有限值并列按证券 ID 稳定择选；初始现金建仓计买入，逐日买/卖权重变化分别计成本，报告换手为半 L1 权重差。收益以 t 日信号对应 t+1 开盘至 t+2 开盘的一日标签估计，不重复叠加5日标签。交易年化252，净收益扣各方向佣金、卖出印花税及双边滑点。此路径是每日再平衡诊断，非 Qlib 成交或T+1保证。缺少 next-open 三种状态时不可算真实可交易 IC；存在时按该辅助状态过滤。成本所需有效标签不足则年化/Sharpe等为 null；Sharpe零方差同样 null，侵蚀用 gross-net。summary 必须披露近似口径。
6. **分布：** 每日样本偏度/超额峰度再按日期平均；`abs(mean IC - mean RankIC)`；同日分位分组保留数值 ties，不能形成5/10个非空组则跳过；各组未来收益减同日全池均值并跨日均值。单调性为组序号与组超额收益的 Spearman。多头收益为最高组超额、空头收益为最低组超额；多头贡献为 `abs(long)/(abs(long)+abs(short))`，零分母 null。

选择给现有输入一个明确的 proxy 和诊断估计，而非新增未协调的 benchmark/执行接口或声称精确实盘回测。缺失必要指标时症状分类跳过该条并附原因，入池所需指标缺失则失败。

### 8. 冗余、症状、适应度和门控

- 冗余使用 Valid 每日截面 Pearson 绝对值的时间均值，再在候选比较因子间取最大；ID 并列按字典序稳定选择。池为空为0；非空池却全部不可比较则拒绝入池，不能把未知相似度视为零风险。Alpha158 为可选映射，缺失/全部不可比较记 null；不凭158列数量推断其真实性。
- 15种症状与现有字段一一对应：保留率过低、符号不一致、时序斜率低、半衰期短、AR1过高、状态间IC差大、高波IC低、风格残差保留低、行业集中、Sharpe侵蚀大、可交易IC损耗大、IC/RankIC差大、多头占比低、分组单调性低、池相关过高。按 `DecaySymptom` 声明顺序稳定输出，不重复。
- 阈值全部读取 `EvolutionConfig`，不新增私有可调门槛。下界触发用 `<`，上界触发用 `>`；冗余症状/门控为 `>=` 以匹配严格 `< max_pool_corr`。
- Fitness 严格采用 `docs/design.md` 的分解：Valid RankICIR + 配置残差bonus，减 decay、turnover、AST complexity、pool correlation penalties；使用配置 epsilon 和复杂度基线。复杂度来自成功 sandbox AST；缺失AST则复杂度项按0记录未知，sandbox门控仍要求完整成功证据。各惩罚为非负量，total等于各项代数和。
- 原始/残差IC和ICIR使用方向统一后的绝对值与配置最小阈值作 `>=` 判断；另检查原始两split方向一致、多头超额严格正、池相关严格小于上限、sandbox完整通过。
- `sandbox_report=None` 允许研究性诊断，但 `sandbox_passed=false`；显式 failed report 则拒绝诊断。所有缺失必要证据汇总到 gate.reasons 和 summary，绝不因空/缺失字段自动 ACCEPT。

`DiagnosisReport.evidence` 记录 Train/Valid 主 ICIR、残差 IC、五分组和 sandbox 的证据是否存在。门控仅依赖这些布尔状态和指标，不解析 summary 或 gate.reasons。残差证据不足时跳过 STYLE_BETA_DRIFT，真实观测为零仍按阈值分类。旧报告缺少 evidence 时按未知处理，不能重新通过门控。

成本诊断先以最后一个有一日标签的日期固定交易窗口，尾部全缺失日期在建仓前排除并说明。在窗口内，建仓/调仓费用和换手独立于收益标签计入；任何实际持仓收益缺失都使 gross/net 年化和 Sharpe 不可用，summary 保留缺失天数与费用估计，不把未知收益当作零或免除费用。

### 9. 验证策略和任务切分

- 数值算子：手算向量、已知线性关系、ties/NaN/退化、交错证券、未来追加不变性；不用只比对同一实现函数的镜像测试。
- 静态/执行：合法现有 SPREAD/SCALED 代码；负 periods、bfill、centered、全局归约、间接I/O、反射、源码别名、顶层副作用；异常、超时、超内存、回收后再次运行。
- 动态：测试可信 causal 程序；单独使用受信任测试夹具绕过静态层注入 lookahead worker，验证动态层确能发现泄漏。测试钩子不能成为生产绕过入口。
- 诊断：独立生成至少300日、足够证券与行业的合成面板，使20/60/120日统计有真实观测；现有32日面板仅用于短样本和契约回归。验证边界标签、状态前缀不变、风格剥离、费用单调、反向重复因子、方向规则、门槛精确相等和JSON往返。
- 真实 M3 集成测试替换服务但不更改固定 Mock 的脚本决策；不要求真实计算恰好复现 Mock 的固定数值/入池结果。
- Linux检查正式资源限制；macOS验证本地监督行为。资源测试使用小而可控的fixture，不在宿主机申请巨量内存。

## Risks / Trade-offs

- [Python/原生扩展不是强隔离] → 限定本地研究用途、静态能力白名单和最小环境；未来面向恶意代码时另加容器/OS权限边界。
- [白名单误拒绝复杂合法代码] → 返回具体违规项，优先建议28个算子，新增语法需独立安全用例。
- [macOS RSS采样存在延迟] → 明示监督能力；正式内存边界在Linux验收，监督失败即停止。
- [长窗口让动态样本全为空] → 添加可推断的历史上下文；缺少成熟对比必须失败。
- [Proxy/交易近似被误用为实证] → summary固定说明、必要字段null；正式基准/回测由M1联调补齐。
- [小横截面/全NaN导致相关性失真] → 明确最小可用样本、有限值序列化和必要指标门控失败策略。

## Migration Plan

保持现有公共签名，按算子、静态、执行、诊断、集成顺序替换M3占位；保留全部Mock与共享样例。新增 evidence 是可选字段，旧记录无需数据迁移即可读取；如需重新门控则重跑诊断。无需启动前端/后端。

apply阶段创建Python3.11虚拟环境，先运行基线检查，再执行M3和全仓检查；将验证命令、平台能力和实测限制记录到交付说明。本轮共享证据字段按 reviewer 的显式要求增加，并在 core-contracts delta 和 PR 中披露。

PR前使用 `ruff check .`、`mypy`、`python -m pytest -ra` 和 `git diff --check`；同时在 `dev,backend` 环境验证已有HTTP契约。本变更不自动commit/push。实现可通过回退M3代码恢复占位，既有序列化报告无版本迁移需求。
