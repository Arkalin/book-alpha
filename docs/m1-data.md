# M1 日行情输入与隔离

`scripts/prepare_data.py` 把逐日原始观察和历史成分区间转换成 Qlib 日频 bin。默认输入为 `base.paths.data_dir/raw_market/`，也可通过 `--source-dir` 指定其他目录。所有日期使用 `YYYY-MM-DD`，证券代码使用交易所前缀和六位代码，例如 `SH600000`、`SZ000001`。

```sh
python scripts/prepare_data.py --config configs/base.yaml --evolution-only
```

进化和基线只需 `--evolution-only`。如需为独立终评准备行情，使用相同输入，指定一个新的 `qlib_dir`，省略该标志。准备程序在临时目录校验数据，成功后一次发布到目标路径。每份数据保留生成时的切分配置。

## 输入格式

如果使用公开行情，下面的命令从本地归档生成同一套原始输入。在仓库根目录执行，`--benchmark-provider` 指向包含两个指数收盘字段的标准 Qlib 日频目录。行情归档及其字段单位见[数据发布页](https://huggingface.co/datasets/joshuaxql/qlib_data)和[源数据说明](https://github.com/joshuaxql/qlib/blob/main/docs/data.md)。

```sh
python -m pip install openpyxl xlrd pypdf
python scripts/prepare_membership.py --archive /path/to/cn_data.zip --end-year 2023 --output data/csi_membership.csv
python scripts/import_market.py --archive /path/to/cn_data.zip --benchmark-provider /path/to/qlib_cn --membership-csv data/csi_membership.csv --evolution-only
python scripts/prepare_data.py --config configs/base.yaml --evolution-only
```

首步依赖用于读取指数公司公告中的 Excel 和 PDF 附件。成员重建从 2015 年末起始名单顺序应用定期和临时变更，按每份公告的指定日期生效，同时检查每个交易日的人数和每个月末的完整名单。[公告目录](../scripts/csi_notices.csv)包含原始附件地址及 SHA-256，首次下载后缓存在 `data/csi_notices/`。归档使用 `SZ302132` 串联原代码 `SZ300114` 的同一证券历史。准备 2024–2025 封存行情时使用独立输出目录，将 `--end-year` 改为 2025，并在后两条命令中省略 `--evolution-only`。

可选参数 `--membership-csv` 接收下表中的成分区间格式。省略时使用归档记录的历史权重快照日期，这些日期可能晚于月内调仓实际生效日。导入器将入池区间与上市期取交集，保留调出后的行情供估值和计算标签。行情包以手记录成交量、以万元记录流通市值，导入器统一换算为股、元，以股数乘以原始 VWAP 重建成交额，以成交股数除以当日流通股数计算换手率。上市交易日缺少收盘报价时按不可交易处理；来源缺数也会触发该条件。

| 文件 | 每行代表 | 字段及单位 |
| --- | --- | --- |
| `daily.csv`，或每股一个 `daily/SH600000.csv` | 一只证券一个交易日 | `datetime, instrument, open, high, low, close, volume, amount, turnover, market_cap, factor, up_limit, down_limit, is_st, is_suspended, industry` |
| `constituents.csv` | 股票池的一段有效成员期 | `universe, instrument, start_date, end_date`。股票池为 `csi300`、`csi500`，起止日期均包含，调出后再次调入需另起一行 |
| `benchmarks.csv` | 基准指数收盘点位 | `datetime, instrument, close`。沪深 300 为 `SH000300`，中证 500 为 `SH000905`。两者按各交易日完整对齐 |

- OHLC 和官方涨跌停价均为未复权人民币元。采用一贯的复权乘数 `factor`，复权价格为原价乘以 `factor`，复权成交量为原始股数除以 `factor`。原始成交额 `amount` 以元计，复权 VWAP 为 `amount / volume * factor`。成交量单位为股，成交额单位为元，换手率使用小数。
- `market_cap` 为当日流通市值（元），`industry` 为当时已知的申万一级行业编码。保留原始缺失值，逐日提供行业变更。不能用最新行业或最新流通股本回填历史。
- `up_limit/down_limit` 使用当日交易所公布的原始限价，以覆盖不同板块、ST、规则切换及上市初期等情况。已确认当日无涨跌幅限制时两个价格均填 0。未获得某侧限价时该侧留空，当天对应收盘状态为空，回测按该方向不可成交处理。
- `is_st` 和 `is_suspended` 使用当日 0/1。股票池内停牌日保留记录并显式标记，可缺失当天成交数据。标签入场或出场遇到停牌时置空。准备程序要求成分期内每个交易日都有来源记录。保留下市或调出前后的实际历史行情，供滚动特征预热和持仓退出使用。
- 在研究窗口前提供历史行情，可预热 Alpha158 滚动表达式。每只股票的上市前日期无需填行。若供应商覆盖短于配置区间，应核查可用交易日并在实验中记录实际区间。

## 读取与标签

```python
from bookalpha.config import load_base_config
from bookalpha.data import load_alpha158, load_forward_returns, load_market_data

cfg = load_base_config("configs/base.yaml")
market = load_market_data(cfg, universe="csi300")
alpha158 = load_alpha158(cfg, universe="csi300")
labels = load_forward_returns(cfg, market=market, horizons=cfg.labels.diagnostic_horizons)
assert alpha158.index.equals(market.index)
```

默认进化进程只打开 `qlib_dir/evolution`，其中报价和动态成分最晚到 Valid 末日。该进程仅需可读的 `evolution/` 子目录。部署时将原始行情与 `holdout/` 置于进化进程权限之外。终评进程可访问 `holdout/`，该目录含 Test 之前的真实历史供因果滚动窗口使用。通过 `scripts/evaluate_test.py` 在冻结实验上读取 Test。交易执行器使用的 `day_future.txt` 末尾多一个工作日，仅用作最后一根日线的右边界，没有行情和成分数据。

因子可见列遵循 `AVAILABLE_FIELDS`。历史收盘涨跌停和停牌标志对因子可见。同日开盘撮合标志和 ST 标志仅在交易层使用。行业按原始字符串编码返回。相同配置、股票池和切分下，Alpha158 使用 Qlib 的 158 个具名量价表达式，与行情共享唯一升序 `(datetime, instrument)` 索引。

每个持有期 h 以交易所日历计算 `open[t+h+1] / open[t+1] - 1`。正式诊断与回测使用 `load_forward_returns`。它为信号日的成员查询真实的入场、出场价；即使在持有期内调出股票池，只要到期仍有可用报价就保留标签。停牌、退市或缺失报价不会把分母或分子移到更远的交易日。内存工具 `compute_forward_returns` 适合合成测试，仅使用传入面板中已有的报价。Train、Valid、Test 各自最后 h+1 个交易日均无该标签。保留加载器返回的 DataFrame 元数据进行计算，其中包含切分边界及交易日历。

在进化服务与终评之间核对 Valid 样本时，给 `load_forward_returns` 传入相同股票池、持有期和 Valid 行情面板。单独加载的 Valid 标签应与 Train + Valid 标签取相同 Valid 索引后的值逐行一致，包括持有期内调出的股票和分段末尾的空值。

准备好行情后，基线训练、因子合成与终评的命令见[回测说明](m1-backtest.md)。
