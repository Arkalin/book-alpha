# M6 实验与报告

从仓库根目录运行。每个矩阵使用独立目录，其中四个子目录以配置名命名。启动前固定配置、Prompt 与代码版本；记录该版本以备复现。

```sh
python scripts/run_ablations.py --runs-dir runs/matrix-01 --budget 50
python scripts/run_ablations.py --runs-dir runs/matrix-01 --budget 50 --resume
```

省略 `--budget` 时沿用各组 YAML 解析后的预算，四组必须同值且为正。显式传入时统一覆盖。批量入口会读取项目 `.env`，已有进程环境变量优先。

调度入口调用 M4 的 `run_evolution_loop`。每次 Valid 定量反馈计一次预算。恢复时先检查四组现有配置快照和 manifest，已满预算完成的组跳过，中断组交由 M4 恢复，尚未启动的组从头运行。对同一目录只启动一个进化进程。

四组用满相同预算后，核对各自的 `config_snapshot.yaml`，将顶层 `config_frozen` 改为 `true`，再调用 M1。除这个标记外，终评要求快照与运行配置一致；普通恢复会比对全部字段。

```sh
python scripts/run_ablations.py --runs-dir runs/matrix-01 --budget 50 --evaluate-frozen
python scripts/export_report.py --runs-dir runs/matrix-01 --out-dir reports/matrix-01 --figures --pptx
```

封存命令先用 M1 校验四组的清单、配置、进化树与 CSI300、CSI500 股票池，确认没有旧的独立终评，再写入四组输入摘要 `.m6-frozen-evaluation`。任何一组不合格时都不会开启 Test 或创建新回执。M1 交接时再次校验摘要，防止输入在两个进程间被改动。

如果 M1 中途退出，保留矩阵回执和各组的 `test_evaluation.sqlite3`，用完全相同的 `--evaluate-frozen` 命令恢复。M1 从回执重放已完成组的结果（包括补回缺失的 JSON），只运行尚未完成的组。发生输入变更、发现没有匹配回执的 Test 结果，或只留有旧版的空矩阵回执时，流程会拒绝终评；不要删除回执后重试。M6 不会自动模拟实证结果。

## 离线预览

```sh
python scripts/export_report.py --runs-dir tests/fixtures/runs --mock-only --out-dir reports/demo
```

`--runs-dir` 指向直接包含各实验目录的父目录。默认只读已完成的真实实验，预览只读已完成的 Mock。输出选择新目录，包含 report.md、可引入报告的 LaTeX 表格、逐表 CSV 和可编辑 slides.md。安装 `.[report]` 并加 `--figures` 可导出按分段绘制的净值图和原创度经验分布图；安装 Pandoc 并加 `--pptx` 生成 PowerPoint。单独使用 CSV 时保留 scope 列。

在论文导言区加入 `\usepackage{array,longtable}`，正文使用 `\input{tables.tex}`（按报告所在目录调整路径），编译两次。预测与交易指标分别成表，每张表重复实验标识，长表在续页重印列名。包含中文的案例请使用支持相应文字的字体和编译环境。

## 指标口径

- 比较四组时先检查 Experiments 表中预算、实际评估数和组名。总入池率为已入池节点数除以获得 Valid 反馈的节点数。分推导类型同时列出其在全部候选中的占比、按候选和按已评估节点的入池率。零分母留空。
- Performance 保留股票池、合成方式、分段和 M1 的原始指标。Coverage 列出两池各合成口径的到货状态。Robustness 保留 M1 的 BH-FDR 和 DSR。
- Test factors 仅列冻结入池节点。每个股票池分别用该池的主期限远期开盘标签，计算已按历史方向定向的因子日度 RankIC，再对有效交易日等权平均。Test derivations 按推导类型汇总，`n_factors` 是有可计算 Test RankIC 的入池因子数，各因子等权。老报告缺少这些字段时为 N/A；不会为补数重开 Test，也不会从组合 RankIC 推断。
- Model importance / Auto factor importance 展示自研因子的 Gain 与绝对 SHAP 贡献占比和在全体特征中的排名。SHAP 只用主池 Valid 中标签有限且至少有一个特征值的样本，按实验随机种子等概率无放回最多取 2,048 行；对每特征取 TreeSHAP 绝对值均值，不计入基准项。迁移池使用同一模型和解释样本，不使用迁移池或 Test 拟合解释。
- Stress windows 分别取 2024-01-01 至 02-29、09-01 至 09-30（含边界）。报告该窗口内实际交易观测数与算术平均单日超额收益、换手；M1 提供的命名子区间指标另表展示。
- Originality 保留每个节点的 Alpha158 相关性和可得的 AST 距离。Critic 拒绝原因占比以全部明确拒绝的审查为分母。Cases 记录节点、父节点、机制或修正、原始来源（书名、页码、chunk ID）、实际检索引用（含修正依据）、门控结果对应的最终状态与 Valid RankIC。样例的数值仅用于演示。
