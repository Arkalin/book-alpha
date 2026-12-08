"""Closed vocabulary and allowed evidence roles for local mechanism cards."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from bookalpha.schemas.common import FactorFamily

Use = Literal["signal", "measurement", "construction", "risk_control", "validation"]


@dataclass(frozen=True)
class Concept:
    en: str
    zh: str
    pattern: re.Pattern[str]
    fields: tuple[str, ...]
    family: FactorFamily


def c(family: FactorFamily, en: str, zh: str, pattern: str, fields: str = "") -> Concept:
    return Concept(en, zh, re.compile(pattern, re.I), tuple(fields.split()), family)


M = FactorFamily.MOMENTUM
R = FactorFamily.REVERSAL
V = FactorFamily.VOLATILITY
L = FactorFamily.LIQUIDITY
Q = FactorFamily.VOLUME_PRICE
T = FactorFamily.HIGHER_MOMENT
S = FactorFamily.STRUCTURE
K = FactorFamily.RISK_CONTROL

CONCEPTS = {
    "non_sync": c(
        L,
        "uneven timing of trades",
        "成交时点不同步",
        r"非同步交易|不同步成交|nonsynchronous trading",
        "trade_timestamps",
    ),
    "daily_range": c(
        L,
        "the span of observed prices",
        "观察到的价格范围",
        r"最高价和最低价|最高最低价|high.to.low price ratio|high.low prices",
        "high low",
    ),
    "momentum": c(
        M,
        "price continuation",
        "价格延续性",
        r"价格动量|动量(?:效应|策略|因子)?|(?<!earnings )\bmomentum\b|relative strength",
        "close",
    ),
    "winner": c(
        M,
        "prior winners",
        "前期强势股",
        r"赢家组合|前期赢家|过去赢家|(?:past|prior|previous) winners?",
        "close",
    ),
    "loser": c(
        R,
        "prior losers",
        "前期弱势股",
        r"输家组合|前期输家|过去输家|(?:past|prior|previous) losers?",
        "close",
    ),
    "reversal": c(
        R,
        "price reversal",
        "价格回补",
        r"价格反转|收益反转|反转效应|短期反转|均值回归|return reversals?|mean[- ]rever\w*",
        "close",
    ),
    "price": c(
        S,
        "price adjustment",
        "股价调整",
        r"股票价格|股价|价格(?:调整|变化|变动|走势|下跌|上升|反应|发现)|"
        r"\b(?:stock prices?|price (?:moves?|adjustments?|discovery|changes?|trends?|declines?))\b",
        "close",
    ),
    "returns": c(
        S,
        "equity returns",
        "股票回报",
        r"(?<!预期)(?:个股|股票|资产|策略)?(?:超额)?(?:收益率|回报)|"
        r"\b(?:stock |equity |excess |strategy |subsequent |future )?returns?\b",
        "close",
    ),
    "expected": c(
        S,
        "expected returns",
        "预期回报",
        r"预期收益(?:率)?|期望收益|expected (?:stock |equity )?returns?",
        "close",
    ),
    "mean_estimate": c(
        K,
        "forecasts of average returns",
        "平均回报预测",
        r"预期收益(?:率)?|期望收益|expected returns?",
        "expected_returns",
    ),
    "performance": c(
        K,
        "investment performance",
        "投资表现",
        r"动量表现|策略表现|策略业绩|投资绩效|portfolio performance|"
        r"out.of.sample performance|investment performance",
        "close",
    ),
    "earnings": c(
        S,
        "reported corporate results",
        "披露时点的经营结果",
        r"盈余动量|盈利能力|盈利质量|盈利水平|预期盈利|盈余公告|应计|财报|"
        r"\b(?:earnings (?:surprises?|momentum|announcements?)|profitability|accruals)\b",
        "point_in_time_financial_statements",
    ),
    "value": c(
        S,
        "valuation relative to fundamentals",
        "基本面相对估值",
        r"账面市值比|账面市场比|市净率|市盈率|价值因子|估值|"
        r"book.to.market|value (?:stocks?|premium|factor)|price.earnings",
        "point_in_time_financial_statements",
    ),
    "size": c(
        S,
        "equity capitalization",
        "公司规模",
        r"公司规模|规模因子|规模效应|市值(?!比)|小盘|大盘股|小公司|"
        r"\b(?:market cap(?:italization)?|firm size|size effect|small[- ]cap|small firms?)\b",
        "market_cap",
    ),
    "large": c(
        S,
        "large-company returns",
        "大盘股收益",
        r"大盘股|大规模股票|大市值股票|large[- ](?:cap|firm|stock)s?",
        "market_cap close",
    ),
    "small": c(
        S,
        "small-company returns",
        "小盘股收益",
        r"小盘股|小规模股票|小市值股票|small[- ](?:cap|firm|stock)s?",
        "market_cap close",
    ),
    "vol": c(
        V,
        "return variability",
        "回报离散程度",
        r"波动率|波动性|收益方差|低波动|股票波动|(?:low[- ]volatility|return variance|"
        r"\bvolatility\b)",
        "close",
    ),
    "idio": c(
        V,
        "stock-specific variability",
        "个股剩余波动",
        r"(?:特质|特异|特有)性?波动(?:率)?|剩余波动|残差波动|"
        r"idiosyncratic (?:return )?(?:volatility|risk)|residual volatility",
        "source_factor_returns close",
    ),
    "tail": c(
        T,
        "extreme loss risk",
        "极端下行风险",
        r"尾部风险|尾部损失|厚尾|肥尾|fat[- ]tail\w*|heavy[- ]tail\w*|tail (?:losses|risk)",
        "close",
    ),
    "skew": c(
        T, "return asymmetry", "回报分布偏向", r"特质偏度|偏度|偏态|\bskew(?:ness)?\b", "close"
    ),
    "kurtosis": c(T, "tail thickness", "分布尾部厚度", r"峰度|\bkurtosis\b", "close"),
    "turnover": c(
        Q,
        "share turnover",
        "个股换手",
        r"换手率|个股换手|股本换手|share turnover|turnover rate",
        "turnover",
    ),
    "volume": c(
        Q,
        "traded share volume",
        "成交股数",
        r"成交量|交易量|\b(?:trading volume|share volume|volume)\b",
        "volume",
    ),
    "amount": c(
        L, "traded value", "成交金额", r"成交额|成交金额|dollar volume|traded value", "amount"
    ),
    "liquidity": c(
        L, "capacity to absorb trades", "承接成交的能力", r"流动性(?!风险溢价)|\b(?:il)?liquidity\b"
    ),
    "spread": c(
        L,
        "the gap between quotes",
        "盘口报价间隔",
        r"买卖[差价]{1,2}|报价价差|报价间隔|有效价差|bid[-– ]ask|quoted spread|effective spread",
        "bid ask",
    ),
    "impact": c(
        L,
        "transaction-induced price displacement",
        "成交引起的价格偏移",
        r"价格冲击|市场冲击|单位成交金额.{0,12}价格|price impact|market impact",
        "signed_trade_sizes trade_prices",
    ),
    "tick": c(
        L,
        "the minimum quote increment",
        "最小报价刻度",
        r"最小(?:报价|价格|变动)单位|报价刻度|\btick size\b",
        "tick_size",
    ),
    "order": c(
        L,
        "order arrival and execution",
        "委托与成交过程",
        r"订单流|订单簿|委托簿|订单不平衡|指令流|限价指令|限价订单|"
        r"order (?:flow|book|imbalance|arrivals?)|limit orders?",
        "order_level_events",
    ),
    "informed": c(
        L,
        "traders with informational advantages",
        "具有信息优势的交易方",
        r"逆向选择|信息(?:不对称|非对称)|知情(?:交易|者)|adverse selection|"
        r"asymmetric information|informed trad\w*",
        "informed_order_identity",
    ),
    "inventory": c(
        L,
        "dealer inventory exposure",
        "做市商库存敞口",
        r"存货风险|存货成本|库存风险|dealer inventories|inventory (?:risk|cost)",
        "dealer_inventory",
    ),
    "auction": c(
        S,
        "the call auction",
        "集合竞价过程",
        r"封闭集合竞价|集合竞价|call auctions?",
        "undisclosed_auction_orders",
    ),
    "limits": c(
        S,
        "trading stops or price boundaries",
        "停牌或价格边界",
        r"涨跌停|涨跌幅限制|停牌|price limits?|trading (?:suspensions?|halts?)",
        "is_limit_up is_limit_down is_suspended",
    ),
    "fills": c(
        L,
        "execution probability",
        "委托获成交的概率",
        r"(?:执行|成交)(?:的)?概率|execution probability|probability of (?:execution|a fill)",
        "order_level_events",
    ),
    "cost": c(
        L,
        "trading frictions",
        "成交摩擦",
        r"交易(?:费用|成本)|成交成本|即时性成本|transaction costs?|trading costs?",
        "realized_transaction_costs",
    ),
    "rebalance": c(
        K,
        "portfolio rebalancing",
        "组合换仓",
        r"再平衡|调仓|换仓|rebalanc\w*|portfolio turnover",
        "source_holdings",
    ),
    "behavior": c(
        S,
        "investor behavioral biases",
        "投资者行为偏差",
        r"过度自信|反应不足|过度反应|锚定效应|underreaction|overreaction|overconfidence|"
        r"anchoring bias",
        "investor_beliefs",
    ),
    "disposition": c(
        S,
        "gain-dependent selling",
        "随盈亏变化的卖出选择",
        r"处置效应|未实现盈利|损失厌恶|disposition effect|capital gain overhang|loss aversion",
        "investor_cost_basis",
    ),
    "sentiment": c(
        S,
        "investor expectations and sentiment",
        "投资者预期与情绪",
        r"投资者情绪|市场情绪|investor sentiment|market sentiment|sentiment surveys?",
        "investor_sentiment_observations",
    ),
    "funding": c(
        S,
        "funding constraints",
        "融资限制",
        r"融资约束|杠杆约束|卖空限制|做空限制|funding constraints?|leverage constraints?|"
        r"short.sale constraints?",
        "funding_constraints",
    ),
    "cov": c(
        K,
        "covariation of returns",
        "收益协动",
        r"协方差(?:矩阵)?|相关系数矩阵|\bcovariances?\b|correlation matrix",
        "source_component_returns",
    ),
    "weights": c(
        K,
        "portfolio weights",
        "组合配置权重",
        r"投资组合权重|资产权重|组合权重|最优权重|持仓权重|portfolio weights?|allocation weights?",
        "source_portfolio_weights",
    ),
    "equal_weight": c(
        K,
        "equal capital weights",
        "资金等额配置",
        r"等权重?|等额配置|equal[- ]weight\w*",
        "source_group_membership",
    ),
    "cap_weight": c(
        K,
        "capitalization-based weights",
        "按市值分配权重",
        r"市值加权|capitalization[- ]weight\w*|cap[- ]weight\w*",
        "market_cap source_group_membership",
    ),
    "risk": c(
        K,
        "overall portfolio risk",
        "组合整体风险",
        r"组合(?:风险|的风险|的?波动率|方差)|portfolio (?:risk|variance|volatility)",
        "source_portfolio_weights source_component_returns",
    ),
    "risk_share": c(
        K,
        "each holding's share of aggregate risk",
        "各持仓分担的整体风险",
        r"风险贡献|风险分摊|risk contributions?|risk shares?",
        "source_portfolio_weights source_component_returns",
    ),
    "risk_parity": c(
        K,
        "risk-balanced allocation",
        "风险均分配置",
        r"风险平价|等风险贡献|风险预算|risk parity|equal risk contributions?|risk budgets?",
        "source_portfolio_weights source_component_returns",
    ),
    "inverse_vol": c(
        K,
        "inverse-volatility weighting",
        "逆波动配置",
        r"波动率倒数(?:加权)?|倒数波动(?:加权)?|inverse[- ]volatility weight\w*",
        "source_component_returns",
    ),
    "optimize": c(
        K,
        "joint return-risk optimization",
        "联合考虑回报与风险的优化",
        r"均值[—– -]+方差(?:最)?优化|均值方差优化|mean[-– ]variance optimiz\w*",
        "expected_returns source_component_returns",
    ),
    "concentration": c(
        K,
        "concentrated positions",
        "持仓集中",
        r"持仓集中|集中持仓|过度集中|concentrated (?:positions|holdings)|"
        r"portfolio concentration",
        "source_portfolio_weights",
    ),
    "drawdown": c(K, "peak-to-trough losses", "从高点回落的损失", r"回撤|\bdrawdowns?\b", "close"),
    "beta": c(
        K,
        "market exposure",
        "对市场的风险暴露",
        r"市场[β贝]塔?|市场风险暴露|市场因子|市场组合|market (?:beta|exposure|portfolio|factor)",
        "source_market_returns",
    ),
    "exposure": c(
        K,
        "factor loadings",
        "因子敏感度",
        r"因子暴露|因子载荷|因子敞口|系统性风险(?:敞口|暴露)|factor (?:loadings?|exposures?)",
        "source_factor_returns",
    ),
    "factor_returns": c(
        K,
        "factor portfolio returns",
        "因子组合回报",
        r"因子收益(?:率)?|因子溢价|factor (?:returns?|premia|premiums?)",
        "source_factor_returns",
    ),
    "factor_vol": c(
        V,
        "factor volatility forecasts",
        "风格组合的预估风险",
        r"因子.{0,9}(?:波动率|波动性)|factor (?:return )?volatility",
        "factor_volatility_forecast",
    ),
    "market_vol": c(
        V,
        "market volatility forecasts",
        "整体市场的预估波动",
        r"市场.{0,9}(?:波动率|波动性)|market volatility",
        "market_volatility_forecast",
    ),
    "crowding": c(
        K,
        "crowded positioning",
        "持仓拥挤",
        r"拥挤(?:度|指标|交易)?|crowd(?:ing|ed trades?)",
        "source_holdings",
    ),
    "long_short": c(
        S,
        "the long and short legs",
        "多空两端",
        r"多空(?:两头|组合|收益)?|多头和空头|long[-– ]short|long and short legs",
        "close",
    ),
    "sort": c(
        S,
        "cross-sectional sorts",
        "截面分组排序",
        r"双重排序|排序法|排序组合|截面.{0,3}排序|排序分组|按.{1,12}(?:排序|分组)|"
        r"portfolio sorts?|cross.sectional sort\w*|sorted portfolios?|decile portfolios?",
        "source_ranking_characteristics",
    ),
    "cross_reg": c(
        K,
        "cross-sectional regression",
        "同一时点的横截面回归",
        r"截面回归|横截面回归|cross.sectional regressions?|fama.{0,3}macbeth",
        "source_exposures source_asset_returns",
    ),
    "time_reg": c(
        K,
        "time-series regression",
        "沿时间估算的回归",
        r"时序回归|时间序列回归|time.series regression",
        "source_factor_returns close",
    ),
    "serial": c(
        K,
        "dependence between successive observations",
        "相邻观测的依赖",
        r"自相关|序列相关|自协方差|autocorrel\w*|serial (?:dependence|correlation)",
        "close",
    ),
    "impute": c(
        K,
        "missing-observation imputation",
        "缺失值填补",
        r"插补|缺失值填补|imput\w*|missing observations?",
        "close",
    ),
    "boot": c(
        K,
        "resampling in contiguous blocks",
        "连续时间块重抽样",
        r"区块自助|块自助|分块自助|区块重抽样|block (?:bootstrap|resampling)|"
        r"bootstrap blocks|block length",
        "source_return_history",
    ),
    "sharpe": c(
        K,
        "risk-adjusted performance estimates",
        "风险调整绩效估计",
        r"夏普(?:比率|率)|信息比率|sharpe ratio|information ratio",
        "source_return_history",
    ),
    "error": c(
        K,
        "estimation uncertainty",
        "估计不确定性",
        r"抽样误差|估计误差|估计不确定性|置信区间|标准误|"
        r"estimati\w* (?:error|uncertainty)|standard errors?|confidence intervals?",
    ),
    "tests": c(
        K,
        "repeated hypothesis testing",
        "反复作显著性检验",
        r"多重检验|多次检验|多重比较|multiple (?:test\w*|comparisons?)",
        "source_test_statistics",
    ),
    "false_pos": c(
        K,
        "spurious discoveries",
        "偶然显著的发现",
        r"假阳性|错误发现|虚假发现|false (?:positives?|discover\w*)",
        "source_test_statistics",
    ),
    "overfit": c(
        K,
        "fitting sample-specific noise",
        "拟合样本特有的噪声",
        r"过拟合|数据窥探|数据挖掘偏差|overfit\w*|data snooping",
        "source_training_design",
    ),
    "oos": c(
        K,
        "evaluation on unseen observations",
        "未参与拟合的数据检验",
        r"样本外|测试集|交叉验证|out.of.sample|cross.validation",
        "source_training_design",
    ),
    "shrink": c(
        K,
        "shrinkage toward a common estimate",
        "向共同参照收缩",
        r"贝叶斯收缩|收缩估计|正则化|\bshrinkage\b|regulari[sz]ation",
        "source_component_returns",
    ),
    "features": c(
        K,
        "predictor selection",
        "筛选解释特征",
        r"特征选择|变量筛选|feature selection|predictor selection",
        "source_training_design",
    ),
    "causal": c(
        K,
        "causal identification",
        "因果识别",
        r"因果识别|因果推断|因果效应|工具变量|causal (?:identification|inference|effects?)|"
        r"instrumental variables?",
        "causal_identification_inputs",
    ),
    "confound": c(
        K,
        "uncontrolled confounding",
        "未排除的混杂",
        r"混杂|混淆因子|遗漏变量|内生性|confound\w*|omitted variables?|endogeneity|collider",
        "causal_identification_inputs",
    ),
    "external": c(
        K,
        "external predictors",
        "外部预测变量",
        r"外生变量|宏观变量|exogenous variables?|external predictors?",
        "source_external_series",
    ),
    "hetero": c(
        K,
        "nonconstant residual variance",
        "残差方差变化",
        r"异方差|heteros[ck]edasticity",
        "source_return_history",
    ),
    "market_residual": c(
        K,
        "the return left after accounting for the market",
        "扣除市场后剩下的回报",
        r"定价误差|与市场因子无关|pricing errors?|market.model residuals?",
        "source_market_returns close",
    ),
    "industry": c(
        K,
        "industry exposures",
        "行业风险暴露",
        r"行业中性|行业敞口|行业暴露|industry exposures?|sector exposures?",
        "industry",
    ),
    "robust_error": c(
        K,
        "dependence-robust standard errors",
        "对序列依赖稳健的误差估计",
        r"Newey.{0,4}West|稳健标准误|robust standard errors?",
        "source_return_history",
    ),
    "orthogonalize": c(
        K,
        "isolating variation unique to a factor",
        "分离因子独有的变动",
        r"正交化|orthogonali[sz]\w*",
        "source_factor_returns",
    ),
    "mispricing": c(
        S,
        "deviations from modeled value",
        "偏离模型估值",
        r"错误定价|定价偏差|mispric\w*",
        "point_in_time_financial_statements",
    ),
    "history_position": c(
        K,
        "historical positions",
        "历史持仓",
        r"历史持仓|historical positions?",
        "portfolio_position_history",
    ),
    "validation_leak": c(
        K,
        "overlapping outcome windows",
        "标签观测窗重叠",
        r"标签重叠|overlapping labels?|concurrent labels?",
        "source_training_labels",
    ),
    "purge": c(
        K,
        "purging overlapping training records",
        "剔除与验证重叠的训练记录",
        r"清除|剔除重叠|purg\w*",
        "source_training_labels",
    ),
    "dimension": c(
        K,
        "principal component extraction",
        "提取主要共同成分",
        r"主成分|principal components?",
        "source_predictor_panel",
    ),
    "armax": c(
        K,
        "an autoregression with outside inputs",
        "含外部输入的自回归模型",
        r"ARMAX",
        "source_external_series",
    ),
    "current_position": c(
        K,
        "the current allocation used as the sole baseline",
        "仅以当期头寸为参照",
        r"当前持仓|current positions?",
        "source_holdings",
    ),
    "formation": c(
        S,
        "portfolio membership",
        "组合的入组方式",
        r"股票分组|投资组合|股票组|portfolios?",
        "source_group_membership",
    ),
    "market_neutral": c(
        K,
        "matching capital on the long and short sides",
        "多空规模等额",
        r"资金中性|dollar.neutral",
        "close",
    ),
    "index_lag": c(
        K,
        "past return-based grouping variables",
        "滞后的收益分组量",
        r"分组变量|indexing variable|return.related index",
        "close source_component_returns",
    ),
    "benchmark": c(
        K,
        "the benchmark series",
        "参照基准收益",
        r"基准收益率|基准回报|benchmark returns?",
        "source_benchmark_returns",
    ),
    "model_error": c(
        K,
        "the part of returns the model leaves unexplained",
        "模型未解释的回报",
        r"未被解释的(?:部分|收益)|unexplained returns?|pricing errors?",
        "source_factor_returns close",
    ),
    "risk_forecast": c(
        K,
        "portfolio risk forecasts",
        "组合事前风险估计",
        r"事前风险估计|ex.ante risk forecast\w*",
        "source_component_returns",
    ),
    "target_risk": c(
        K,
        "risk targeting",
        "按目标风险约束仓位",
        r"目标波动率|波动率目标|volatility target\w*",
        "source_component_returns",
    ),
    "risk_tolerance": c(
        K,
        "changing appetite for risk",
        "风险承受意愿变化",
        r"风险容忍|risk tolerance",
        "source_factor_returns",
    ),
    "tail_robust": c(
        K, "robust regression", "稳健回归", r"稳健回归|robust regressions?", "source_return_history"
    ),
    "penalty": c(
        K,
        "limiting model flexibility",
        "约束模型自由度",
        r"正则化|惩罚项|regulari[sz]ation|penalt(?:y|ies)",
        "source_training_design",
    ),
    "position_quality": c(
        K,
        "an estimated quality characteristic",
        "估计的质量特征",
        r"质量得分|quality score",
        "point_in_time_financial_statements",
    ),
    "composition_risk": c(
        K,
        "portfolio exposures and the dependence between return sources",
        "收益源暴露和彼此协动",
        r"收益源|return sources?",
        "source_factor_returns source_portfolio_weights",
    ),
    "formation_history": c(
        K,
        "a rolling historical sample",
        "滚动历史数据",
        r"滚动回归|历史收益率序列|rolling regression|historical return history",
        "source_return_history",
    ),
    "holding_constraint": c(
        K,
        "portfolio concentration controls",
        "限制持仓集中度",
        r"持仓集中|行业权重|concentration (?:limits?|controls?)",
        "source_portfolio_weights",
    ),
}


# An edge is permission to interpret a particular argument, not mere co-occurrence.
# Input/output roles can be reversed only where the predicate's grammar permits it.
@dataclass(frozen=True)
class Edge:
    subject: str
    object: str
    use: Use
    verbs: frozenset[str]


def edge(s: str, o: str, use: Use, verbs: str) -> Edge:
    return Edge(s, o, use, frozenset(verbs.split()))


EDGES = (
    edge("momentum", "returns", "signal", "up down predict absent persist"),
    edge("momentum", "price", "signal", "predict absent persist reverse"),
    edge("momentum", "factor_returns", "construction", "set measure"),
    edge("momentum", "performance", "validation", "up down absent fail"),
    edge("momentum", "exposure", "risk_control", "reflect depend"),
    edge("momentum", "tail", "risk_control", "up lead"),
    edge("winner", "returns", "signal", "up persist reverse"),
    edge("loser", "returns", "signal", "up down reverse"),
    edge("reversal", "price", "signal", "predict absent reverse"),
    edge("reversal", "returns", "signal", "predict up down absent"),
    edge("large", "small", "signal", "predict lead up"),
    edge("earnings", "momentum", "validation", "explain lead measure"),
    edge("earnings", "returns", "signal", "up down predict explain absent"),
    edge("value", "returns", "signal", "up down predict absent"),
    edge("value", "expected", "signal", "up down predict absent"),
    edge("size", "returns", "signal", "up down predict absent"),
    edge("size", "expected", "signal", "up down predict absent"),
    edge("size", "weights", "construction", "measure depend set"),
    edge("small", "large", "signal", "up down"),
    edge("size", "formation", "construction", "set measure"),
    edge("cap_weight", "weights", "construction", "set measure"),
    edge("vol", "returns", "signal", "up down predict absent"),
    edge("vol", "expected", "signal", "up down predict absent"),
    edge("vol", "drawdown", "risk_control", "up down lead"),
    edge("idio", "returns", "signal", "up down predict absent"),
    edge("idio", "expected", "signal", "up down predict absent"),
    edge("skew", "returns", "signal", "up down predict absent"),
    edge("tail", "risk", "risk_control", "up depend reflect"),
    edge("kurtosis", "tail", "measurement", "measure reflect"),
    edge("turnover", "liquidity", "measurement", "measure reflect absent fail"),
    edge("turnover", "impact", "measurement", "up down absent fail"),
    edge("turnover", "returns", "signal", "up down predict absent"),
    edge("volume", "price", "measurement", "confirm diverge absent up down"),
    edge("volume", "serial", "validation", "up down"),
    edge("volume", "returns", "signal", "up down predict"),
    edge("turnover", "expected", "signal", "up down predict absent"),
    edge("volume", "liquidity", "measurement", "measure reflect absent fail"),
    edge("amount", "liquidity", "measurement", "measure reflect absent fail"),
    edge("spread", "cost", "measurement", "measure reflect up"),
    edge("spread", "liquidity", "measurement", "measure reflect down"),
    edge("impact", "liquidity", "measurement", "measure reflect down"),
    edge("tick", "spread", "measurement", "up down set"),
    edge("order", "impact", "measurement", "up down lead"),
    edge("order", "fills", "measurement", "measure up down set"),
    edge("order", "informed", "validation", "measure absent fail"),
    edge("informed", "spread", "measurement", "lead up explain"),
    edge("informed", "cost", "measurement", "lead up explain"),
    edge("inventory", "spread", "measurement", "lead up explain"),
    edge("auction", "order", "measurement", "fail hide"),
    edge("limits", "price", "risk_control", "delay lead"),
    edge("limits", "vol", "risk_control", "up down"),
    edge("limits", "liquidity", "risk_control", "up down delay"),
    edge("cost", "returns", "risk_control", "down absent"),
    edge("cost", "performance", "risk_control", "down absent"),
    edge("rebalance", "cost", "risk_control", "up down lead"),
    edge("behavior", "price", "validation", "lead explain delay"),
    edge("behavior", "momentum", "validation", "lead explain"),
    edge("behavior", "reversal", "validation", "lead explain"),
    edge("disposition", "momentum", "validation", "lead explain"),
    edge("disposition", "price", "validation", "lead explain predict"),
    edge("sentiment", "returns", "validation", "predict up down explain"),
    edge("sentiment", "momentum", "validation", "predict up down explain"),
    edge("funding", "beta", "validation", "explain up down"),
    edge("funding", "returns", "validation", "explain up down"),
    edge("cov", "risk", "risk_control", "set measure up down"),
    edge("cov", "weights", "construction", "set measure"),
    edge("weights", "risk", "risk_control", "set measure up down"),
    edge("risk_parity", "risk_share", "construction", "equal set"),
    edge("inverse_vol", "risk_parity", "construction", "equal absent"),
    edge("risk_parity", "drawdown", "risk_control", "up down"),
    edge("concentration", "risk", "risk_control", "up lead"),
    edge("concentration", "tail", "risk_control", "up lead"),
    edge("optimize", "weights", "construction", "set sensitive"),
    edge("mean_estimate", "weights", "construction", "set sensitive"),
    edge("beta", "returns", "validation", "explain predict absent fail"),
    edge("exposure", "expected", "validation", "explain predict absent fail"),
    edge("exposure", "factor_returns", "measurement", "measure explain"),
    edge("exposure", "risk", "risk_control", "measure explain up down"),
    edge("factor_returns", "cov", "risk_control", "explain measure set"),
    edge("factor_vol", "crowding", "measurement", "measure reflect"),
    edge("sort", "factor_returns", "construction", "measure set"),
    edge("sort", "returns", "validation", "measure set"),
    edge("sort", "long_short", "construction", "set measure"),
    edge("equal_weight", "long_short", "construction", "set measure"),
    edge("cross_reg", "factor_returns", "measurement", "measure set"),
    edge("cross_reg", "expected", "validation", "measure set explain"),
    edge("time_reg", "exposure", "measurement", "measure set"),
    edge("serial", "impute", "validation", "explain measure fail"),
    edge("serial", "returns", "validation", "predict absent fail"),
    edge("serial", "error", "validation", "up down measure fail"),
    edge("boot", "serial", "validation", "preserve"),
    edge("boot", "error", "validation", "measure"),
    edge("boot", "sharpe", "validation", "measure"),
    edge("sharpe", "error", "validation", "sensitive measure"),
    edge("tests", "false_pos", "validation", "up down lead"),
    edge("overfit", "oos", "validation", "down lead fail"),
    edge("overfit", "performance", "validation", "down lead"),
    edge("features", "overfit", "validation", "up down lead"),
    edge("shrink", "error", "validation", "up down"),
    edge("shrink", "cov", "measurement", "measure set"),
    edge("shrink", "idio", "measurement", "measure set"),
    edge("confound", "causal", "validation", "fail absent lead"),
    edge("hetero", "error", "validation", "fail measure up"),
    edge("robust_error", "serial", "validation", "measure"),
    edge("industry", "exposure", "risk_control", "down measure"),
    edge("armax", "external", "measurement", "set"),
    edge("purge", "validation_leak", "validation", "down"),
    edge("beta", "market_residual", "measurement", "measure set"),
    edge("behavior", "mispricing", "validation", "lead explain"),
)
