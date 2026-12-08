"""Controlled vocabulary and source-data contracts for the v3 fallback."""

from __future__ import annotations

from dataclasses import dataclass

from .local_tag_lexicon import K, L, M, Q, R, S, T, V
from .local_tags_v2 import _proxy


@dataclass(frozen=True)
class Term:
    en: str
    zh: str
    fields: tuple[str, ...]
    pattern: str
    proxy: str = ""


def t(en: str, zh: str, fields: str, en_pattern: str, zh_pattern: str, proxy: str = "") -> Term:
    return Term(en, zh, tuple(fields.split()), rf"\b(?:{en_pattern})\b|(?:{zh_pattern})", proxy)


# A source series is not a daily input merely because a similar daily
# statistic exists. The few permitted substitutions are scoped by use.
PROXIES = {
    "bars": _proxy(
        "daily_activity_friction",
        "transaction_costs bid ask",
        "high low close amount",
        ("measurement", "construction", "risk_control", "validation"),
        "Separate high- and low-friction candidates using past ranges and traded value; "
        "neither identifies quoted spreads, fills or fees.",
        "用已知的日振幅和成交额划分摩擦大小；不能辨认盘口价差、成交过程或手续费。",
    ),
    "basket": _proxy(
        "local_equity_basket",
        "benchmark_returns constituent_history",
        "close",
        ("signal", "measurement", "construction", "risk_control", "validation"),
        "Define a point-in-time local stock universe and an explicit return reference; "
        "the original index, constituents and exposures are not recovered.",
        "用当时可知的本地股票范围和明示的收益基准近似，不重建原指数、成分或敞口。",
    ),
    "portfolio": _proxy(
        "historical_basket_risk",
        "portfolio_holdings expected_returns portfolio_returns factor_exposures",
        "close market_cap",
        ("measurement", "construction", "risk_control", "validation"),
        "Estimate on an explicitly specified historical equity basket with lagged inputs; "
        "this illustrates the method, not the original positions or forecasts.",
        "在明示成分的历史股票篮子上用滞后输入估计；用于演示方法，不能还原原持仓与预测。",
    ),
    "test": _proxy(
        "dated_daily_validation",
        "model_features training_labels strategy_trials",
        "close",
        ("measurement", "construction", "risk_control", "validation"),
        "Use dated daily equity features and outcomes only after they are observed for evaluation; "
        "this does not reproduce the original model, trials or inference.",
        "用时点明确的日频股票特征，在结果已可观测后评价；不能复现来源模型、试验或统计推断。",
    ),
    "behavior": _proxy(
        "price_response_diagnostic",
        "investor_beliefs",
        "close turnover",
        ("measurement", "validation"),
        "Examine lagged price response alongside trading activity as a diagnostic; "
        "daily bars cannot identify any investor's beliefs or establish a behavioral cause.",
        "对照滞后价格反应与成交活动作诊断；日线无法识别账户信念或证明行为归因。",
    ),
}


CONCEPTS = {
    M: {
        "momentum": t(
            "return momentum",
            "收益惯性",
            "close",
            r"momentum|price continuation",
            "动量|价格延续|收益延续",
        ),
        "ts_momentum": t(
            "own-history momentum",
            "自身历史趋势",
            "close",
            r"time[- ]series momentum|absolute momentum",
            "时间序列动量|绝对动量",
        ),
        "xs_momentum": t(
            "relative return momentum",
            "横截面强弱",
            "close",
            r"cross[- ]sectional momentum|relative strength|(?:trailing|prior|past) winners",
            "横截面动量|相对强弱|前期赢家|强势股",
        ),
        "trend": t(
            "trend tracking",
            "走势跟踪",
            "close",
            r"trend[- ]follow(?:ing|ers?)|price trends?|uptrends?|downtrends?|trends?",
            "趋势跟踪|趋势跟随|趋势|上涨走势|下跌走势",
        ),
        "moving_average": t(
            "smoothed trailing price",
            "历史价格平滑线",
            "close",
            r"moving averages?|exponential smoothing|moving[- ]average crossovers?",
            "移动平均(?:线)?|均线|指数平滑",
        ),
        "ma_convergence": t(
            "convergence or divergence of smoothed price trends",
            "平滑价格走势的聚散",
            "close",
            r"moving average convergence[-– ]divergence|MACD",
            "指数平滑异同移动平均线|MACD指标",
        ),
        "breakout": t(
            "range breakout",
            "越过历史区间",
            "high low close",
            r"breakouts?|price channels?|trading[- ]range breaks?",
            "突破|价格通道|通道交易",
        ),
        "autocorrelation": t(
            "serial return dependence",
            "收益的时间依赖",
            "close",
            r"autocorrelations?|serial (?:correlation|dependence)|price drift",
            "自相关|序列相关|收益漂移",
        ),
    },
    R: {
        "reversion": t(
            "mean reversion",
            "向常态价格回归",
            "close",
            r"mean[- ]rever(?:sion|t\w*)",
            "均值回归",
        ),
        "reversal": t(
            "a reversal in price direction",
            "价格运动转向",
            "close",
            r"(?:short[- ]term |return |price |trend )?reversals?",
            "超跌反弹|短期反转|价格反转|趋势反转|反转",
        ),
        "rsi": t(
            "balance of recent up and down price moves",
            "近来上涨与下跌幅度的对比",
            "close",
            r"relative strength index|RSI",
            "相对强弱指数|相对强弱指标|RSI指标",
        ),
        "contrarian": t(
            "contrarian positioning",
            "逆势配置",
            "close",
            r"contrarian\w*|pullbacks?|price bounces?|(?:prior|past) losers",
            "逆向投资|逆势|回调|前期输家",
        ),
        "overreaction": t(
            "excessive price response",
            "价格过度调整",
            "investor_beliefs close",
            r"overreact\w*",
            "过度反应",
            "behavior",
        ),
        "pairs": t(
            "relative price pairs",
            "配对相对价格",
            "close",
            r"pairs? trading|statistical arbitrage|cointegrat\w*",
            "配对交易|统计套利|协整",
        ),
    },
    V: {
        "realized_vol": t(
            "observed volatility",
            "已观察价格波动",
            "close",
            r"realized volatility|return variances?|standard deviations?|volatility",
            "已实现波动(?:率)?|收益方差|标准差|波动率",
        ),
        "low_vol": t(
            "low-volatility selection",
            "筛选低波动标的",
            "close",
            r"low[- ](?:volatility|vol) (?:stocks?|anomal\w*|investing|effect)|low[- ]volatility",
            "低波(?:动(?:率)?)?",
        ),
        "low_risk": t(
            "stock selection by lower estimated risk",
            "按较低估计风险选股",
            "portfolio_holdings close",
            r"low[- ]risk (?:stocks?|investing|anomal\w*|effect)",
            "低风险选股|低风险股票|低风险投资",
            "portfolio",
        ),
        "range": t(
            "daily price range",
            "日价格区间",
            "high low close",
            r"true ranges?|ATR|high[- ]low ranges?|price ranges?",
            "真实波幅|日振幅|振幅",
        ),
        "vol_band": t(
            "volatility-scaled price bands",
            "随波动调整的价格区间",
            "close",
            r"Bollinger bands?|volatility bands?",
            "布林带|布林通道|波动通道",
        ),
        "cluster": t(
            "persistent return variance",
            "波动的时序持续性",
            "close",
            r"(?:[EGT]?GARCH)|volatility clustering|conditional heteroskedasticity",
            "波动聚集|条件异方差|GARCH",
        ),
        "beta": t(
            "market sensitivity",
            "大盘敏感度",
            "close benchmark_returns",
            r"(?:market |systematic )?betas?",
            "贝塔|市场贝塔|系统性风险暴露",
            "basket",
        ),
        "idio": t(
            "residual return volatility",
            "残差收益的波动",
            "close benchmark_returns",
            r"idiosyncratic (?:risk|volatility)|residual volatility",
            "特质波动(?:率)?|残差波动(?:率)?|特质风险",
            "basket",
        ),
        "drawdown": t(
            "peak-to-trough loss",
            "峰谷回落幅度",
            "close",
            r"(?:maximum )?drawdowns?",
            "最大回撤|回撤",
        ),
        "implied": t(
            "option-implied volatility",
            "期权报价蕴含的波动预期",
            "option_quotes",
            r"implied volatilit(?:y|ies)|volatility smile|VIX",
            "隐含波动(?:率)?|波动率微笑",
        ),
    },
    L: {
        "liquidity": t(
            "ability to trade without moving prices",
            "低冲击成交能力",
            "transaction_costs",
            r"illiq\w*|liquidity",
            "流动性",
            "bars",
        ),
        "spread": t(
            "bid–offer gap",
            "买卖报价间隔",
            "bid ask",
            r"bid[-– ]ask spreads?|quoted spreads?|bid[-– ]offer spreads?",
            "买卖价差|报价价差|买卖差价",
            "bars",
        ),
        "turnover": t(
            "share turnover",
            "持股交换活跃度",
            "turnover",
            r"(?:share |stock )?turnover(?: rate)?",
            "换手(?:率)?",
        ),
        "strategy_turnover": t(
            "portfolio rebalancing frequency",
            "组合换仓程度",
            "portfolio_holdings",
            r"portfolio turnover|strategy turnover",
            "组合换手|策略换手",
            "portfolio",
        ),
        "amihud": t(
            "price move per traded value",
            "单位成交额的价格冲击",
            "close amount",
            r"Amihud|price impact per dollar",
            "阿米胡德|单位成交额(?:的)?价格冲击",
        ),
        "friction": t(
            "execution friction",
            "交易执行的摩擦",
            "transaction_costs",
            r"(?:market|price) impact|slippage|(?:trading|transaction|execution) costs?",
            "交易成本|成交成本|交易摩擦|市场冲击|价格冲击|滑点",
            "bars",
        ),
        "order_flow": t(
            "directional order pressure",
            "委托方向压力",
            "order_level_events",
            r"order (?:flow|imbalance|books?)|market depth|limit orders?",
            "订单流|订单不平衡|订单簿|盘口深度|市场深度|限价单",
        ),
    },
    Q: {
        "volume": t(
            "quantity traded",
            "交易数量",
            "volume",
            r"(?:trading |share )?volumes?|trading activity",
            "成交量|交易活跃度|量能",
        ),
        "amount": t(
            "value traded",
            "交易金额",
            "amount",
            r"dollar volume|traded value|trading value",
            "成交额|交易金额",
        ),
        "breadth": t(
            "market participation breadth",
            "个股参与面",
            "close constituent_history",
            r"(?:market )?breadth(?: (?:line|data|indicators?))?|"
            r"advance[-– ]decline(?: line| ratio)?|"
            r"advancing (?:stocks|issues)|declining (?:stocks|issues)",
            "市场宽度|市场广度|涨跌家数|上涨家数|下跌家数",
            "basket",
        ),
        "directional_volume": t(
            "volume on the advancing or declining side",
            "上涨侧或下跌侧的成交量",
            "close volume constituent_history",
            r"up volume|down volume|advancing volume|declining volume",
            "上涨成交量|下跌成交量",
            "basket",
        ),
        "breadth_divergence": t(
            "divergence of market participation from prices",
            "市场参与面与价格的分歧",
            "close constituent_history",
            r"breadth divergence|divergence between (?:market )?breadth and (?:stock )?prices?",
            "市场(?:宽度|广度)(?:与股价)?背离|市场宽度与价格分歧",
            "basket",
        ),
        "new_extrema": t(
            "counts of stocks at new extrema",
            "刷新高低点的股票数",
            "high low constituent_history",
            r"new highs? (?:and|minus|versus) (?:new )?lows?|new (?:highs|lows)",
            "创新高(?:股票|家数)?|创新低(?:股票|家数)?",
            "basket",
        ),
        "divergence": t(
            "divergence of trading activity and price",
            "成交活跃度与价格分歧",
            "volume close",
            r"price[- ]volume divergence|on[- ]balance volume|OBV|money flow(?: index)?",
            "量价背离|量价|能量潮|资金流量指标",
        ),
        "vwap": t(
            "trade-weighted average price",
            "按成交加权的均价",
            "vwap",
            r"VWAP|volume[- ]weighted average prices?",
            "成交量加权平均价|成交均价",
        ),
    },
    T: {
        "skew": t(
            "distribution asymmetry",
            "收益分布偏斜",
            "close",
            r"(?:return )?skew(?:ness)?|(?:return|distribution(?:al)?) asymmetry",
            "偏度|收益不对称|分布不对称",
        ),
        "kurtosis": t(
            "return tail concentration",
            "收益尾端集中程度",
            "close",
            r"(?:return )?kurtosis|leptokurt\w*",
            "峰度|尖峰厚尾",
        ),
        "tail": t(
            "exposure to extreme outcomes",
            "极端收益风险",
            "close",
            r"tail risks?|fat[- ]tailed|fat tails?|extreme return risks?|"
            r"extreme returns?|crash risks?|"
            r"expected shortfall|value[- ]at[- ]risk",
            "尾部风险|厚尾|肥尾|极端收益|崩盘风险|预期损失|在险价值",
        ),
        "coskew": t(
            "asymmetric co-movement with the market",
            "与大盘的非对称联动",
            "close benchmark_returns",
            r"co[- ]?skewness",
            "协偏度|协同偏度",
            "basket",
        ),
    },
    S: {
        "size": t(
            "company capitalization",
            "公司资本规模",
            "market_cap",
            r"market capitalization|market cap|firm size|size effect|small[- ]cap(?: stocks)?",
            "市值|规模效应|小盘(?:股)?",
        ),
        "value": t(
            "valuation relative to fundamentals",
            "相对基本面估值",
            "point_in_time_financial_statements",
            r"value (?:stocks?|factor|premium|effect|investing)|book[- /]to[- /]market|"
            r"price[- ]to[- ](?:book|earnings)|valuation ratios?",
            "估值|账面市值比|市净率|市盈率|价值因子|价值溢价",
        ),
        "earnings": t(
            "news in corporate earnings",
            "公司盈余新信息",
            "point_in_time_financial_statements",
            r"earnings (?:surprises?|announcements?|momentum)|"
            r"post[- ]earnings[- ]announcement drift|PEAD",
            "盈余(?:意外|公告|动量)|财报公告|业绩超预期|公告后漂移",
        ),
        "fundamentals": t(
            "reported operating characteristics",
            "披露的经营特征",
            "point_in_time_financial_statements",
            r"accruals?|asset growth|corporate investment|investment factor|"
            r"operating profitability|gross profitability|profitability factor|fundamental data",
            "应计|资产增长|投资因子|基本面数据|盈利(?:能力|因子)|经营利润",
        ),
        "limits": t(
            "daily exchange price bands",
            "交易所每日价格上下限",
            "is_limit_up is_limit_down",
            r"daily price limits?|price[- ]limit\w*|limit[- ]up|limit[- ]down",
            "涨跌停|涨停|跌停|涨跌幅限制|价格限制",
        ),
        "halt": t(
            "trading interruptions",
            "可交易性中断",
            "is_suspended",
            r"trading (?:halts?|suspensions?)|suspended (?:stocks?|trading)",
            "停牌|交易中断",
        ),
        "calendar": t(
            "calendar-linked return variation",
            "与交易日历相关的收益分化",
            "close",
            r"seasonality|calendar effects?|day[- ]of[- ]the[- ]week|"
            r"January effect|turn[- ]of[- ]the[- ]month",
            "季节性|日历效应|一月效应|月末效应|星期效应",
        ),
        "underreaction": t(
            "slow price response",
            "价格反应滞后",
            "investor_beliefs close",
            r"underreact\w*|limited attention|investor attention|anchor(?:ing|ed)",
            "反应不足|有限注意|投资者注意|锚定",
            "behavior",
        ),
        "disposition": t(
            "gain-loss asymmetry in selling",
            "盈亏状态下不同的卖出倾向",
            "investor_cost_basis",
            r"disposition effect|realization utility",
            "处置效应|实现效用",
        ),
        "sentiment": t(
            "investor sentiment",
            "投资者情绪",
            "sentiment_observations",
            r"(?:investor|market|news) sentiment|sentiment (?:surveys?|index)|news feeds?",
            "投资者情绪|市场情绪|情绪调查|新闻情绪",
        ),
        "arbitrage": t(
            "constraints on correcting mispricing",
            "纠正误价的约束",
            "arbitrage_capacity",
            r"limits? to arbitrage|short[- ]sale constraints?|funding constraints?",
            "套利限制|套利约束|卖空限制|融资约束",
        ),
        "market_efficiency": t(
            "informational efficiency",
            "信息反映效率",
            "strategy_trials",
            r"(?:market|informational) efficiency|"
            r"efficient markets? hypothesis|random walks?",
            "市场有效性|有效市场假说|随机游走",
            "test",
        ),
        "loss_aversion": t(
            "loss-sensitive investor decisions",
            "投资者对亏损更敏感",
            "investor_beliefs",
            r"loss aversion|representativeness heuristic|investor overconfidence|"
            r"prospect theory|behavioral biases?",
            "损失厌恶|亏损厌恶|代表性启发|过度自信|前景理论|行为偏差",
            "behavior",
        ),
    },
    K: {
        "optimization": t(
            "portfolio allocation optimization",
            "优化组合配置",
            "portfolio_holdings expected_returns",
            r"portfolio optimiz\w*|mean[- –]variance (?:optimiz\w*|allocation|portfolio\w*)|"
            r"efficient frontiers?",
            "组合优化|均值方差优化|有效前沿",
            "portfolio",
        ),
        "cov": t(
            "estimated joint return variation",
            "估计收益联动",
            "close portfolio_holdings",
            r"covariances?|shrinkage (?:estimat\w*|covariance)|correlation matr(?:ix|ices)",
            "协方差|收缩估计|相关矩阵",
            "portfolio",
        ),
        "risk_parity": t(
            "balancing portfolio risk contributions",
            "均衡组合风险贡献",
            "portfolio_holdings",
            r"risk parity|equal risk contributions?",
            "风险平价|等风险贡献",
            "portfolio",
        ),
        "min_var": t(
            "minimum-variance allocation",
            "最小组合方差配置",
            "portfolio_holdings",
            r"(?:minimum|minimal|global minimum)[- ]variance(?: portfolios?)?",
            "最小方差(?:组合)?",
            "portfolio",
        ),
        "exposure": t(
            "controlling factor exposures",
            "控制公共因子暴露",
            "factor_exposures close",
            r"factor exposures?|factor neutraliz\w*|market[- ]neutral\w*|"
            r"beta neutral\w*|hedging|neutraliz\w*",
            "因子暴露|风险敞口|市场中性|贝塔中性|中性化|对冲",
            "portfolio",
        ),
        "industry": t(
            "industry neutralization",
            "削减行业方向暴露",
            "industry close",
            r"(?:industry|sector) (?:neutral\w*|exposures?)",
            "行业中性|行业暴露|行业敞口",
        ),
        "diversification": t(
            "diversification",
            "分散资产配置",
            "portfolio_holdings",
            r"diversif\w+|position sizing|volatility targeting|risk budgeting",
            "分散化|分散投资|头寸规模|仓位管理|风险预算|目标波动",
            "portfolio",
        ),
        "reward_risk": t(
            "risk-adjusted scoring",
            "按风险折算业绩",
            "portfolio_returns",
            r"(?:Sharpe|Sortino|information) ratios?|risk[- ]adjusted (?:performance|returns?)",
            "夏普(?:比率)?|索提诺|信息比率|风险调整(?:后)?收益",
            "portfolio",
        ),
        "forward_test": t(
            "chronological out-of-sample testing",
            "按时间留样验证",
            "training_labels model_features",
            r"cross[- ]validat\w*|walk[- ]forward(?: test(?:ing)?| analysis)?|"
            r"out[- ]of[- ]sample (?:test\w*|validation|evaluation)|holdout (?:set|period)",
            "交叉验证|走步验证|滚动验证|样本外(?:检验|测试|验证)|留出集",
            "test",
        ),
        "gap_split": t(
            "separation of overlapping labels",
            "隔离跨期重叠标签",
            "training_labels",
            r"purg(?:e|ing) (?:observations|labels|samples)|"
            r"purg(?:ed|ing) cross[- ]validation|embargo(?:ing)?",
            "净化验证|净化样本|隔离期|删去重叠标签",
            "test",
        ),
        "multiplicity": t(
            "adjustments for repeated searches",
            "反复搜索的显著性校正",
            "strategy_trials",
            r"multiple (?:test\w*|comparisons)|data[- ]snoop\w*|"
            r"false discovery rates?|(?:White'?s )?reality check",
            "多重(?:检验|比较)|数据窥探|错误发现率|现实检验",
            "test",
        ),
        "resampling": t(
            "resampling observed histories",
            "对已知序列重取样",
            "strategy_trials",
            r"bootstrapp?\w*|re[- ]sampl\w*|permutation tests?|"
            r"Monte Carlo simulat\w*|randomization tests?",
            "自助法|重抽样|重采样|置换检验|蒙特卡罗模拟",
            "test",
        ),
        "fit": t(
            "fit to sample noise",
            "对样本噪声的拟合",
            "strategy_trials",
            r"(?:risk of )?over[- ]?fit\w*|curve[- ]fitt\w*|in[- ]sample optimiz\w*|"
            r"parameter (?:search|optimiz\w*|sensitivity|stability)|"
            r"on[- ]sample (?:fitting|optimiz\w*)",
            "过拟合(?:风险)?|曲线拟合|参数(?:搜索|寻优|敏感性|稳定性)|样本内优化",
            "test",
        ),
        "features": t(
            "selection of model predictors",
            "筛选预测变量",
            "model_features",
            r"feature (?:selection|importance|engineering)|dimensionality reduction|"
            r"principal component analysis",
            "特征选择|特征工程|特征重要性|降维|主成分分析",
            "test",
        ),
        "regularize": t(
            "penalizing model complexity",
            "惩罚模型复杂度",
            "model_features",
            r"regul(?:ariz\w*|aris\w*)|ridge regression|LASSO|elastic net",
            "正则化|岭回归|弹性网|稀疏惩罚",
            "test",
        ),
        "causal": t(
            "identification of causal effects",
            "识别因果效应",
            "identification_design",
            r"causal inference|confound\w*|endogeneity|instrumental variables?|"
            r"difference[- ]in[- ]differences",
            "因果推断|混杂|内生性|工具变量|双重差分",
        ),
        "bias": t(
            "timing or selection bias in evaluation",
            "评估的时点或样本偏差",
            "strategy_trials",
            r"(?:backtest|selection|look[- ]ahead|survivorship) bias|"
            r"look[- ]ahead leakage|data leakage|information leakage",
            "回测偏差|选择偏差|前视偏差|幸存者偏差|数据泄露|信息泄露",
            "test",
        ),
        "backtest": t(
            "historical strategy simulation",
            "历史策略模拟",
            "strategy_trials",
            r"back[- ]?test\w*|trading (?:system|strategy) evaluation",
            "回测|交易系统评估",
            "test",
        ),
        "significance": t(
            "statistical evidence tests",
            "统计证据检验",
            "strategy_trials",
            r"significance tests?|hypothesis test\w*|t[- ]tests?|"
            r"confidence intervals?|regression analysis|permutation",
            "显著性检验|假设检验|置信区间|回归分析|统计检验",
            "test",
        ),
        "ml": t(
            "learned prediction rules",
            "从样本学习预测规则",
            "model_features training_labels",
            r"machine learning|random forests?|gradient boost\w*|neural networks?|"
            r"support vector machines?|decision trees?",
            "机器学习|随机森林|梯度提升|神经网络|支持向量机|决策树",
            "test",
        ),
    },
}


OUTCOMES = {
    "net_return": t(
        "returns after trading frictions",
        "扣除成交摩擦后的回报",
        "close transaction_costs",
        r"net returns?|net profits?|after[- ]cost returns?|net performance",
        "净收益|净回报|扣除(?:交易)?成本后",
        "bars",
    ),
    "relative_return": t(
        "performance relative to a reference basket",
        "相对基准篮子的回报",
        "close benchmark_returns",
        r"excess returns?|active returns?|abnormal returns?|alpha",
        "超额收益|异常收益|超额回报|阿尔法",
        "basket",
    ),
    "return": t(
        "investment returns",
        "投资回报",
        "close",
        r"returns?(?! on equity)|profit(?:s|ability)?|(?:trading|investment) gains?",
        "收益(?:率)?|回报|获利",
    ),
    "strategy_return": t(
        "the return series of the specified strategy",
        "所述策略的收益序列",
        "portfolio_returns close",
        r"(?:simulated |hypothetical |backtested )?(?:series of )?"
        r"(?:trading |strategy |portfolio )returns?",
        "策略收益|组合收益|模拟回报",
        "portfolio",
    ),
    "price_level": t(
        "price levels",
        "价格水平",
        "close",
        r"(?:stock |market )?prices?(?! (?:movement|direction|change|trend|discovery|adjustment))",
        r"股价|价格(?!变动|方向|调整|走势|变化|发现)",
    ),
    "direction": t(
        "price moves",
        "价格变动",
        "close",
        r"price (?:movement|direction|change)s?|market (?:moves?|direction)",
        "价格(?:变动|方向|走势|变化)|市场方向",
    ),
    "turns": t(
        "market turning points",
        "市场转折",
        "close",
        r"market (?:turns?|turning points?)|market (?:tops?|bottoms?)",
        "市场转折点?|市场见顶|市场见底|大盘转折",
    ),
    "shortfall": t(
        "departure from the target execution price",
        "实际成交对目标价的偏离",
        "transaction_costs",
        r"execution (?:quality|prices?)|implementation shortfall",
        "成交质量|执行偏差",
        "bars",
    ),
    "net_accuracy": t(
        "the rate of correct trade decisions",
        "交易判断的正确率",
        "close strategy_trials",
        r"(?:winning|profitable) trades?|win[- ]rate|hit[- ]rate|rate of correct predictions",
        "胜率|盈利交易比例|命中率",
        "test",
    ),
    "continuation": t(
        "persistence of a move",
        "行情延续程度",
        "close",
        r"(?:price |return )?(?:continuation|persistence)|follow[- ]through",
        "走势延续|价格持续|收益持续|趋势持续",
    ),
    "dispersion": t(
        "dispersion of returns",
        "收益离散程度",
        "close",
        r"(?:return )?variances?|return dispersion|"
        r"(?:range|magnitude) of fluctuations? (?:in|of) (?:an? )?(?:[\w’'-]+ )?returns?",
        "方差|收益离散|收益波幅",
    ),
    "uncertainty": t(
        "uncertainty in estimated parameters",
        "参数估计的不确定程度",
        "strategy_trials",
        r"standard errors?|sampling (?:error|variability)|parameter (?:uncertainty|error)",
        "标准误|样本误差|估计不确定性",
        "test",
    ),
    "expected": t(
        "estimated mean returns",
        "估计的平均回报",
        "expected_returns close",
        r"expected returns?|expected profitability",
        "预期收益(?:率)?|期望回报|期望收益",
        "portfolio",
    ),
    "risk": t(
        "investment risk",
        "投资风险",
        "close",
        r"(?:market |downside |investment )?risks?",
        "下行风险|投资风险|风险",
    ),
    "portfolio_risk": t(
        "portfolio risk",
        "组合总体风险",
        "close portfolio_holdings",
        r"portfolio risk",
        "组合风险",
        "portfolio",
    ),
    "loss": t("losses", "投资亏损", "close", r"(?:portfolio |trading )?losses", "损失|亏损|跌幅"),
    "position": t(
        "portfolio allocations",
        "组合中的资金分配",
        "portfolio_holdings",
        r"position sizes?|(?:portfolio |optimal )?weights?|allocations?|holdings?|"
        r"(?:long|short) positions?|rebalanc\w*",
        "头寸|仓位|权重|资产配置|持仓|再平衡",
        "portfolio",
    ),
    "strategy": t(
        "a systematic trading rule",
        "系统交易规则",
        "strategy_trials",
        r"(?:trading|investment|selection) (?:strateg(?:y|ies)|systems?|rules?)|"
        r"(?:long[- ]short|sorted) portfolios?",
        "投资策略|交易策略|交易系统|选股策略|多空组合|分组组合|因子指数",
        "test",
    ),
    "signal": t(
        "trade entry or exit signals",
        "入场出场信号",
        "close",
        r"(?:buy|sell|trading|entry|exit) signals?|(?:trade )?(?:entries|exits)|"
        r"buy and sell|trading decisions?|(?:stop[- ]loss|stop) orders?",
        "买卖信号|交易信号|信号|开仓|入场|出场|平仓|买点|卖点|止损",
    ),
    "forecast": t(
        "predictive accuracy",
        "预测准确程度",
        "model_features training_labels",
        r"forecast(?:ing)? (?:accuracy|errors?|performance)|prediction (?:accuracy|errors?)|"
        r"predictive (?:power|accuracy)|classification accuracy|generaliz\w*",
        "预测(?:误差|精度|准确率|能力)|泛化(?:能力|误差)",
        "test",
    ),
    "robustness": t(
        "stability on unseen data",
        "未参与拟合数据上的稳定性",
        "strategy_trials",
        r"out[- ]of[- ]sample (?:returns?|performance|results?)|robustness|"
        r"model stability|out[- ]of[- ]sample",
        "样本外(?:表现|收益|结果)?|稳健性|模型稳定性",
        "test",
    ),
    "significance_metric": t(
        "strength of statistical evidence",
        "统计证据强度",
        "strategy_trials",
        r"statistical significance|p[- ]values?|t[- ]statistic\w*|"
        r"false positives?|type [iI]+ errors?|estimation (?:error|uncertainty)",
        "统计显著性|显著性|假阳性|估计误差|抽样误差",
        "test",
    ),
    "efficiency_info": t(
        "how promptly prices reflect information",
        "价格反映信息的及时性",
        "close",
        r"price discovery|price adjustment|information incorporation|"
        r"adjustment (?:speed|delay)",
        "价格发现|价格调整|信息反映|调整速度",
    ),
    "capacity": t(
        "attainable trading capacity",
        "可实现的交易容量",
        "amount transaction_costs",
        r"(?:trading |strategy )capacity|tradability|marketability|fill rates?",
        "交易容量|可交易性|成交概率|成交率",
        "bars",
    ),
    "test_result": t(
        "historical evaluation results",
        "历史评估结果",
        "strategy_trials",
        r"back[- ]?test (?:results?|performance|bias)|strategy performance|test results?",
        "回测(?:结果|表现|偏差)|策略表现|检验结果",
        "test",
    ),
    "noise": t(
        "sensitivity to noise",
        "对噪声的敏感性",
        "close",
        r"(?:market |price |sampling )?noise|false (?:signals?|breakouts?)|whipsaws?",
        "噪声|虚假(?:信号|突破)|来回反转",
    ),
    "participation": t(
        "participation in an advance or decline",
        "上涨或下跌的个股参与面",
        "close constituent_history",
        r"participation|(?:the )?market (?:advance|decline)|"
        r"(?:market|index) (?:strength|weakness)|"
        r"(?:number|proportion|percentage) of "
        r"(?:rising|falling|advancing|declining) (?:stocks|issues)",
        "市场参与|市场强弱|指数强弱",
        "basket",
    ),
    "high_risk_peer": t(
        "stocks selected for high risk",
        "选出的高风险股票",
        "close portfolio_holdings",
        r"high[- ]risk stocks",
        "高风险股",
        "portfolio",
    ),
    "high_vol_peer": t(
        "stocks selected for high volatility",
        "选出的高波动股票",
        "close",
        r"high[- ](?:volatility|vol) stocks",
        "高波动股",
    ),
}
