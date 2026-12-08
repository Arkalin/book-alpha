# M1 回测与冻结评估

## 独立运行 Alpha158 基线

在仓库根目录使用 Python 3.11 环境。将原始行情、动态成分和基准指数放到配置指定的数据目录后，运行以下命令。输入文件格式、字段单位及自定义路径见[数据准备说明](m1-data.md)。

```sh
python -m pip install -e ".[backtest]"
python scripts/prepare_data.py --config configs/base.yaml --evolution-only
python scripts/run_baseline.py --config configs/ablations/full.yaml --exp-id alpha158
```

已建好 `evolution/` 数据时，直接执行最后一条命令。脚本在主股票池的 Train 上拟合 Qlib `LGBModel`，用 Valid 早停，随后在两段分别回测。默认结果写入 `runs/alpha158/backtest/csi300_alpha158_baseline.json`，其中 `test` 为 `null`。该入口可独立于 Agent 和沙箱运行。相同文件已经存在时脚本会报错，比较新配置可换用新的 `--exp-id`。

## 对冻结实验执行终评

由进化模块提供 `runs/<exp_id>/manifest.json`、`config_snapshot.yaml` 和 `evolution_tree.jsonl`。清单须标记为已完成的真实实验，并与目录名及已诊断候选数一致。冻结参数、提示词与因子池后，在最终配置快照顶层设置 `config_frozen: true`。终评进程需能读取该配置对应的 `evolution/` 和 `holdout/`。

以下以已有的实验目录 `runs/full-frozen/` 为例。

```sh
python scripts/evaluate_test.py --runs-dir runs --exp-id full-frozen --universes csi300 csi500
```

脚本在主股票池拟合一次各合成模型，随后将相同模型用于两个股票池。入池因子来自通过门控的节点，自研因子由 M3 的 `execute_factor_in_sandbox` 重新计算。运行含已诊断候选的正式实验需要 M3 的生产沙箱实现。独立基线目录只包含基线报告，正式终评要使用进化模块交付的实验目录。

每个股票池的输出文件名为 `backtest/<universe>_<mode>.json`。

| 文件名中的模式 | 比较目的 |
| --- | --- |
| `equal_weight`、`rolling_icir` | 入池因子逐日做 MAD 去极值、行业及对数流通市值中性化和标准化。前者等权，后者在 Train、Valid 和 Test 均按主股票池的历史 RankICIR 逐日加权。 |
| `lightgbm` | 只用自研因子拟合树模型。 |
| `alpha158_baseline`、`alpha158_incremental` | 分别使用 Alpha158、Alpha158 加自研因子。在同一股票池和同一分段比较两者的扣费后表现，结合增量模型的 `feature_importance` 及自研因子 Gain 占比查看贡献。 |

以默认的 5 日标签为例，交易日 `t` 收盘时，最新可用的标签来自 `t-6` 的信号，该笔收益到 `t` 开盘才确定。滚动合成在主股票池上取信号日属于 `[t-120, t-6]` 的日度 RankIC，包含两端，计算各因子的权重。Test 初期可沿用窗口内有效的 Valid 观测，各分段末尾跨界的标签仍留空。两个股票池在同一天使用同一组主池权重，即使只评估中证 500 也遵循这条规则。

没有入池因子时，各股票池只输出 Alpha158 基线。首次终评将清单、配置、进化树和股票池选择的摘要写入实验目录的 `test_evaluation.sqlite3`。运行中断后可用原参数重试。成功后重复相同命令会从数据库恢复 JSON，可用于补回丢失的报告。更改冻结内容后，同一目录会拒绝再次评估。

比较不同版本的 `rolling_icir` 报告时，请查看 `metadata.icir_weight_protocol`。新终评的 `daily_matured_primary_rank_icir` 表示逐日滚动，`icir_window` 和 `icir_lag` 记录实际配置。用新版程序恢复旧版已完成的回执时，报告会标记为 `fixed_valid_end_weights`，沿用原有回测数值。旧版已锁定但尚未完成的滚动评估需要用原版本续跑。

## 解读结果

- **先看分段与日期。** `train` 包含拟合期表现，`valid` 参与模型早停，`test` 是冻结后评估。按 `daily[].split` 分段绘图。各段从首日收盘的现金账户和基准净值 1 开始，下一交易日开盘最早可以成交。基准指数分别为沪深 300 和中证 500。
- **预测能力。** `ic` 和 `rank_ic` 分别是逐日截面 Pearson 相关和秩相关的均值。对应 ICIR 使用日序列均值除以样本标准差。分组单调性检查分组序号与各组平均远期收益的秩相关。五组的高减低平均收益按 `252 / 持有期` 折算为 `long_short_annual_return`，这是费用前的因子诊断值。样本不足或分母为零时，相应指标为 `null`。
- **交易收益。** Qlib 在开盘按方向过滤涨跌停及停牌，并限制 ST 或已调出证券的新买入。净收益扣除佣金、卖出印花税和单边滑点。`annual_return` 按 252 个交易日复利年化，`excess_annual_return` 根据组合净值与基准净值的比值计算。`sharpe` 使用日净收益，`information_ratio` 使用日净收益减基准日收益，两者均做年化。`daily_turnover` 是每日买卖成交金额之和占前一日资产的比例再取均值，回撤以非正小数记录。
- **样本与报价。** 查看 `daily` 的起止日期和 `metadata.held_past_quote_coverage`。后者列出持仓延续到来源报价终止之后的证券及其覆盖末日，这类证券的估值沿用最后有效价格。若用公开的指数权重快照重建成员区间，调入调出反映该数据源可见的日期；快照之间发生的变动需要用指数公司的生效日记录另行核对。
- **统计稳健性。** 正式终评的 `robustness` 记录候选评估数、入池数与比例、各类退出数量及配置覆盖的极端子区间。`bh_fdr_significant_ratio` 以主池 Valid 的全部已诊断候选为分母，对各候选的日 RankIC 均值检验做 BH 校正。`deflated_sharpe_ratio` 使用 Test 日净收益和试验次数；缺少可用样本时保留空值。
