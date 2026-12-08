"""Specific grammatical frames for arguments a binary predicate cannot represent."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .local_tag_lexicon import Use


@dataclass(frozen=True)
class Frame:
    subject: str
    object: str
    verb: str
    use: Use
    pattern: re.Pattern[str]
    # The frame ties these auxiliary roles to its named capture groups.
    supporting: tuple[tuple[str, str], ...] = ()


def _frame(
    subject: str,
    obj: str,
    verb: str,
    use: Use,
    expression: str,
    *supporting: tuple[str, str],
) -> Frame:
    return Frame(subject, obj, verb, use, re.compile(expression, re.I), supporting)


FRAMES = (
    _frame(
        "tests",
        "oos",
        "repeated_alpha_selection",
        "validation",
        r"(?P<s>number of (?:alphas|strategies) being tested)[^.]{0,23}(?P<v>increases?)"
        r"[^.]{0,10}(?P<o>out.of.sample test)[^.]{0,15}more biased",
    ),
    _frame(
        "momentum",
        "returns",
        "price_based_momentum",
        "signal",
        r"(?P<s>past prices?) (?:do )?(?P<v>predict\w*) (?P<o>future (?:expected )?performance)"
        r"[^.]{0,45}(?:labeled|known as|called) [“\"]?momentum",
    ),
    _frame(
        "momentum",
        "performance",
        "momentum_quality",
        "validation",
        r"(?P<s>low quality|jumpy)[^.]{0,29}(?P<o>momentum stocks?)[^.]{0,35}"
        r"(?P<v>weaker performance)",
    ),
    _frame(
        "vol",
        "risk_share",
        "marginal_risk",
        "risk_control",
        r"(?P<s>standalone volatility),?[^.]{0,18}(?P<v>also on) their "
        r"(?P<o>contribution to total portfolio volatility)",
    ),
    _frame(
        "optimize",
        "error",
        "stabilized_optimization",
        "construction",
        r"(?P<s>mean.variance portfolios?) that (?P<v>constrain) the mean, volatility, "
        r"and correlation inputs to reduce (?P<o>sampling error)",
    ),
    _frame(
        "behavior",
        "momentum",
        "behavior_alternatives",
        "validation",
        r"(?P<o>momentum) (?P<v>is) an (?P<s>overreaction) phenomenon,"
        r" or it is an underreaction phenomenon",
    ),
    _frame(
        "shrink",
        "cov",
        "precision_regularization",
        "measurement",
        r"(?P<s>GLASSO|graphical LASSO) (?P<v>estimates?) the precision matrix"
        r" \((?P<o>inverse covariance matrix)\)[^.]{0,65}(?:constraints|penali[sz]ations)",
    ),
    _frame(
        "overfit",
        "oos",
        "overfit_diagnostic",
        "validation",
        r"(?P<s>model overfits)[^.]{0,64}(?P<v>strategies fail) (?P<o>out.of.sample)",
    ),
    _frame(
        "serial",
        "spread",
        "covariance_estimator",
        "measurement",
        r"(?P<v>estimat\w*)[^.]{0,26}(?P<s>serial covariance) (?P<o>spread estimator)",
    ),
    _frame(
        "serial",
        "returns",
        "serial_test",
        "validation",
        r"portmanteau tests? (?:thus )?(?P<v>confirm\w*|detect\w*)[^.]{0,24}"
        r"(?P<s>serial dependence)[^.]{0,29}(?P<o>return series)",
    ),
    _frame(
        "shrink",
        "penalty",
        "complexity_penalty",
        "validation",
        r"(?P<s>shrinkage techniques?) (?P<v>appl\w*) a "
        r"(?P<o>penalty for increased model complexity)",
    ),
    _frame(
        "benchmark",
        "risk",
        "benchmark_risk",
        "risk_control",
        r"(?P<v>must bear) the (?P<o>benchmark risk)[^.]{0,14}"
        r"the (?P<s>volatility of the benchmark itself)",
    ),
    _frame(
        "exposure",
        "idio",
        "joint_factor_fit",
        "measurement",
        r"(?P<v>consistent estimates) for the (?P<s>factor return matrix)[^.]{0,30}"
        r"(?P<o>idiosyncratic variances)",
    ),
    _frame(
        "winner",
        "returns",
        "absent",
        "validation",
        r"(?P<s>(?:past|prior) winners?) (?P<v>fail(?:s|ed)? to|do not|did not)"
        r"(?: continue to)? (?P<o>outperform)",
    ),
    _frame(
        "winner",
        "returns",
        "absent",
        "validation",
        r"(?P<v>no (?:clear )?evidence)[^.]{0,17}(?P<s>past winners)"
        r"[^.]{0,16}(?P<o>outperform)",
    ),
    _frame(
        "formation_history",
        "expected",
        "rolling_coefficients",
        "measurement",
        r"(?P<s>最近[^。;；]{0,5}参数[^。;；]{0,7}估计值)[^。;；]{0,7}"
        r"(?P<v>取平均值)[^。;；]{0,31}(?P<o>预测(?:月频)?收益率)",
    ),
    _frame(
        "industry",
        "risk",
        "industry_hedge",
        "risk_control",
        r"(?P<s>多头组合为按权重配置所有属于行业)[^。;；]{0,6}[;；]"
        r"(?P<v>PI\d+的空头组合按同样资金量配置)(?P<o>国家因子组合)",
        ("o", "beta"),
    ),
    _frame(
        "idio",
        "long_short",
        "residual_long_short",
        "construction",
        r"(?P<v>做多|多)(?P<s>最低IVOL组)[^。;；]{0,6}(?P<o>做空最高IVOL组)"
        r"[^。;；]{0,18}特质性波动率",
    ),
    _frame(
        "rebalance",
        "equal_weight",
        "rebalancing_condition",
        "construction",
        r"(?P<v>if you can) (?P<s>rebalance),? move to the (?P<o>equal weight portfolio)",
    ),
    _frame(
        "boot",
        "serial",
        "preserve",
        "validation",
        r"(?P<s>resampl\w* (?:the )?(?:data )?in blocks|resampl\w* blocks)"
        r"[^.]{0,66}(?P<v>preserv\w*|maintain\w*|retain\w*)"
        r"[^.]{0,26}(?P<o>(?:time.series )?dependenc\w*|correlations?)",
    ),
    _frame(
        "boot",
        "error",
        "random_blocks",
        "validation",
        r"(?P<s>selecting the blocks)[^.]{0,32}(?P<v>randomly)"
        r".{0,54}(?P<o>equivalent to selecting)[^.]{0,18}indices at random",
    ),
    _frame(
        "boot",
        "error",
        "block_bias",
        "validation",
        r"(?P<s>naive.{0,5} bootstrap estimators)[^.]{0,23}(?P<v>larger biases)"
        r"[^.]{0,48}(?P<o>blocks of blocks)",
    ),
    _frame(
        "spread",
        "liquidity",
        "measure",
        "measurement",
        r"(?P<v>estimat\w*) the (?P<s>bid[-– ]ask spread)"
        r"(?: and volatility)? as (?:proxies|a proxy) for (?P<o>illiquidity|liquidity)",
    ),
    _frame(
        "daily_range",
        "spread",
        "range_decomposition",
        "measurement",
        r"(?P<s>high.to.low price ratio) (?P<v>reflects?)"
        r" (?:fundamental )?volatility as well as the (?P<o>bid[-– ]ask spread)",
        ("v", "vol"),
    ),
    _frame(
        "non_sync",
        "serial",
        "trade_timing_bias",
        "validation",
        r"(?P<s>nonsynchronous trading) (?P<v>induces?|introduces?|causes?)"
        r" (?P<o>negative (?:lag.\d+ )?autocorrelation\w*)",
    ),
    _frame(
        "volume",
        "liquidity",
        "volume_price_friction",
        "measurement",
        r"(?P<s>少量的交易)[^。;；]{0,8}(?P<v>价格变化较大)[^。;；]{0,10}"
        r"(?P<o>流动性较差)",
        ("v", "price"),
    ),
    _frame(
        "tick",
        "spread",
        "quote_tick",
        "measurement",
        r"(?P<s>最小报价单位过大)[^。;；]{0,16}(?P<o>买卖价差)(?P<v>比较大|扩大)",
    ),
    _frame(
        "sort",
        "long_short",
        "within_leg_weights",
        "construction",
        r"(?P<o>多[、,]?空两[头端])[^。;；]{0,14}(?P<v>均采用|分别采用)"
        r"(?P<s>等权重?配置)",
        ("s", "equal_weight"),
    ),
    _frame(
        "purge",
        "validation_leak",
        "purge_overlap",
        "validation",
        r"(?P<s>purge) from the training set [^.]{0,33}(?P<o>labels? overlap\w* in time)"
        r"[^.]{0,39}(?P<v>test(?:ing)? set)",
    ),
    _frame(
        "history_position",
        "current_position",
        "position_smoothing",
        "risk_control",
        r"(?P<v>smoother risk estimate)[^.]{0,85}(?P<s>historical positions)"
        r"[^.]{0,34}(?P<o>present set of positions|current positions)",
    ),
    _frame(
        "turnover",
        "liquidity",
        "turnover_incomplete",
        "measurement",
        r"(?P<s>换手率)[^。;；]{0,45}(?P<v>并不能全面|不能准确地|无法完全)"
        r"[^。;；]{0,22}(?P<o>流动性)",
    ),
    _frame(
        "turnover",
        "liquidity",
        "activity_impact_gap",
        "measurement",
        r"(?P<s>换手率)[^。;；]{0,60}(?P<v>没有考虑价格变动)[^。;；]{0,38}"
        r"(?P<o>价格冲击成本)(?:很高|非常高|过大)",
        ("o", "impact"),
    ),
    _frame(
        "spread",
        "cost",
        "quote_immediacy",
        "measurement",
        r"(?P<s>买卖价差)(?P<v>越小|越大)[^。;；]{0,17}(?P<o>立即执行交易的成本)"
        r"(?:越小|越大)",
    ),
    _frame(
        "auction",
        "order",
        "hide",
        "measurement",
        r"(?P<s>封闭式集合[竞竟]价)[^。;；]{0,25}(?P<v>不披露|不公开)"
        r"[^。;；]{0,9}(?P<o>订单)",
    ),
    _frame(
        "momentum",
        "factor_returns",
        "conditional_momentum",
        "validation",
        r"(?P<v>控制了?规模和低波动因子)[^。;；]{0,6}(?P<s>动量因子)的(?P<o>超额收益)"
        r"[^。;；]{0,23}(?:下降|减少|减弱)",
        ("v", "size"),
        ("v", "vol"),
    ),
    _frame(
        "size",
        "returns",
        "size_long_short",
        "construction",
        r"(?P<v>做多)(?P<s>小市值)[^。;；]{0,19}(?P<o>做空大市值)[^。;；]{0,24}"
        r"(?:规模因子|月均收益率)",
    ),
    _frame(
        "size",
        "model_error",
        "specification_size",
        "validation",
        r"(?P<v>定价模型.{0,7}设定有误)[^。;；]{0,7}(?P<s>公司规模)"
        r"[^。;；]{0,17}(?P<o>收益中未被解释的部分)(?:负相关|呈负关联)",
    ),
    _frame(
        "risk_forecast",
        "risk",
        "ex_ante_validation",
        "validation",
        r"(?P<s>事前风险估计)(?P<v>不准确|有偏)[^。;；]{0,15}(?P<o>组合的表现)",
    ),
    _frame(
        "risk_parity",
        "risk",
        "nested_risk",
        "construction",
        r"(?P<o>风险平价)[^。;；]{0,27}(?P<v>追求|使得)[^。;；]{0,12}"
        r"(?P<s>风险贡献)(?:相同|相等)",
    ),
    _frame(
        "sharpe",
        "vol",
        "sharpe_sampling",
        "validation",
        r"(?P<s>波动率较大的资产)[^。;；]{0,12}历史回测[^。;；]{0,12}"
        r"(?P<v>获得|得到)(?P<o>更高的夏普比率)",
    ),
    _frame(
        "cov",
        "risk_share",
        "dependence_share",
        "risk_control",
        r"(?P<o>贡献度)(?P<v>取决于)[^。;；]{0,50}(?P<s>相关性)",
    ),
    _frame(
        "exposure",
        "holding_constraint",
        "joint_constraints",
        "risk_control",
        r"(?P<v>同时考虑)(?P<s>因子暴露)[^。;；]{0,13}(?P<o>可投资性的约束)"
        r"[^。;；]{0,25}(?:换手率|流动性)",
        ("o", "liquidity"),
    ),
    _frame(
        "reversal",
        "price",
        "rebound_after_overreaction",
        "validation",
        r"(?P<o>stock prices?) (?P<v>rebound\w*|revert\w*)"
        r" after (?:investors? )?(?P<s>overreact\w*)",
        ("s", "behavior"),
    ),
    _frame(
        "reversal",
        "returns",
        "prior_return_reversal",
        "signal",
        r"(?P<s>短期历史收益率|前期收益率)(?:和|与)(?P<o>未来(?:预期)?收益率|后续收益率)"
        r"[^。;；]{0,10}(?P<v>负相关)",
    ),
    _frame(
        "kurtosis",
        "tail",
        "reflect",
        "measurement",
        r"(?P<s>kurtosis) (?P<v>shows?|measures?|characterizes?) (?P<o>extreme .{0,14}returns?)"
        r"[^.]{0,18}\btails?\b",
    ),
    _frame(
        "vol",
        "price",
        "measure",
        "measurement",
        r"(?P<s>realized volatility) (?P<v>measures?|reflects?) "
        r"(?P<o>uncertainty in stock prices?)",
    ),
    _frame(
        "volume",
        "price",
        "confirm",
        "measurement",
        r"(?P<s>成交量)(?:伴随|配合)(?P<o>价格变动|价格变化|股价变化)"
        r"[^。;；]{0,14}(?P<v>确认|验证)趋势",
    ),
    _frame(
        "industry",
        "returns",
        "industry_control",
        "risk_control",
        r"(?P<v>control|remove) (?P<s>industry exposure) to (?:isolate|assess) (?P<o>stock "
        r"returns)",
    ),
    _frame(
        "momentum",
        "performance",
        "momentum_vol_target",
        "risk_control",
        r"(?P<s>目标波动率)[^。;；]{0,16}(?P<v>提升|改善|提高)"
        r"[^。;；]{0,15}(?P<o>动量(?:组合|策略)的表现)",
    ),
    _frame(
        "vol",
        "returns",
        "geometric_drag",
        "validation",
        r"(?P<s>收益率(?:的)?波动)[^。;；]{0,10}(?P<v>使得|造成)"
        r"(?P<o>几何平均)[^。;；]{0,9}(?:小于算数平均|小于算术平均|小于零)",
    ),
    _frame(
        "cost",
        "performance",
        "after_cost_return",
        "risk_control",
        r"(?P<s>考虑(?:了)?交易成本后)[^。;；]{0,24}(?P<o>收益率)[^。;；]{0,20}"
        r"(?P<v>下降|降低|转负)",
    ),
    _frame(
        "cost",
        "performance",
        "after_cost_return",
        "risk_control",
        r"(?P<s>交易成本)[^。;；]{0,18}(?P<o>(?:因子)?样本外表现)(?P<v>变差|下降)",
    ),
    _frame(
        "rebalance",
        "cost",
        "rebalance_optimization",
        "risk_control",
        r"(?P<s>优化交易算法)[^。;；]{0,15}(?P<v>降低|压低)"
        r"(?P<o>了?换手率和成本)",
    ),
    _frame(
        "turnover",
        "liquidity",
        "fail",
        "measurement",
        r"(?P<s>换手率)(?:并)?(?:与|和)(?P<o>流动性)[^。;；]{0,6}(?P<v>并不相同|不等同)",
    ),
    _frame(
        "tail_robust",
        "tail",
        "robust_tails",
        "validation",
        r"(?P<s>稳健回归)[^。;；]{0,28}(?P<v>适应|处理|缓解)[^。;；]{0,10}"
        r"(?P<o>肥尾|厚尾)",
    ),
    _frame(
        "beta",
        "model_error",
        "alpha_intercept",
        "measurement",
        r"(?P<v>截距项)[^。;；]{0,22}(?P<o>收益率)[^。;；]{0,7}"
        r"(?P<s>无法被多因子模型解释)",
    ),
    _frame(
        "cov",
        "risk_forecast",
        "rolling_covariance",
        "measurement",
        r"(?P<s>历史收益率序列)(?P<v>计算|估计)[^。;；]{0,24}(?P<o>协方差矩阵)",
    ),
    _frame(
        "shrink",
        "cov",
        "measure",
        "measurement",
        r"(?P<s>贝叶斯收缩)[^。;；]{0,16}(?P<v>应用于|应用到)"
        r"[^。;；]{0,18}(?P<o>协方差矩阵)",
    ),
    _frame(
        "concentration",
        "tail",
        "concentrated_tails",
        "risk_control",
        r"(?P<s>持仓过度集中)[^。;；]{0,50}(?P<o>尾部风险)[^。;；]{0,13}"
        r"(?P<v>造成较大损失|放大损失)",
    ),
    _frame(
        "exposure",
        "weights",
        "exposure_weights",
        "construction",
        r"(?P<v>决定|确定)(?P<o>(?:个股|股票|组合)权重)[^。;；]{0,20}"
        r"(?P<s>因子.{0,4}暴露)[^。;；]{0,22}(?P<cap>市值)",
        ("cap", "size"),
    ),
    _frame(
        "exposure",
        "weights",
        "exposure_weights",
        "construction",
        r"(?P<o>成分权重|组合权重)[^。;；]{0,4}(?P<s>质量得分)[^。;；]{0,6}"
        r"(?P<cap>股票市值)(?P<v>共同决定)",
        ("cap", "size"),
        ("s", "position_quality"),
    ),
    _frame(
        "formation_history",
        "exposure",
        "rolling_style",
        "validation",
        r"(?P<s>滚动回归)(?P<v>估计)[^。;；]{0,23}(?P<o>时变风格暴露)[^。;；]{0,37}"
        r"(?:风格稳定性|风格漂移)",
    ),
    _frame(
        "composition_risk",
        "risk",
        "joint_exposures",
        "risk_control",
        r"(?P<o>投资组合的风险)[^。;；]{0,6}(?P<s>暴露)[^。;；]{0,15}"
        r"(?:相关性|协方差)[^。;；]{0,8}(?P<v>有关|决定)",
    ),
    _frame(
        "composition_risk",
        "risk_share",
        "source_risk_share",
        "risk_control",
        r"(?P<s>收益源)[^。;；]{0,13}波动越大[^。;；]{0,19}"
        r"(?P<o>组合风险的贡献)[^。;；]{0,35}(?P<v>也越大)",
    ),
    _frame(
        "vol",
        "risk_tolerance",
        "risk_appetite",
        "measurement",
        r"(?P<v>用|使用)因子收益率和(?P<s>波动率)[^。;；]{0,23}"
        r"(?P<o>风险容忍指标)",
    ),
    _frame(
        "beta",
        "market_residual",
        "market_removal",
        "measurement",
        r"(?P<s>市场的收益率)[^。;；]{0,14}(?P<v>排除|剔除)[^。;；]{0,13}"
        r"(?P<o>个股异常收益率)",
    ),
    _frame(
        "cap_weight",
        "weights",
        "set",
        "construction",
        r"(?P<v>用|采用|使用)(?P<s>市值加权)[^。;；]{0,13}(?P<o>配置|构建组合)",
    ),
    _frame(
        "industry",
        "risk",
        "industry_hedge",
        "risk_control",
        r"(?P<s>做多该行业)[^。;；]{0,20}(?P<v>做空国家因子)[^。;；]{0,15}"
        r"(?P<o>对冲组合)",
        ("v", "beta"),
    ),
    _frame(
        "cost",
        "impact",
        "cost_components",
        "measurement",
        r"(?P<s>交易成本)[^。;；]{0,25}(?P<v>显性成本和隐性成本)[^。;；]{0,31}"
        r"(?P<o>市场冲击成本)",
        ("v", "spread"),
    ),
    _frame(
        "sharpe",
        "formation",
        "tangent_mix",
        "construction",
        r"(?P<o>portfolio)[^.]{0,43}(?P<s>maximum Sharpe ratio)[^.]{0,35}"
        r"(?P<v>mixture of portfolio)",
        ("s", "mean_estimate"),
    ),
    _frame(
        "armax",
        "external",
        "add_external",
        "measurement",
        r"(?P<s>ARMAX)[^.]{0,17}(?P<v>adds?|includes?) (?P<o>input variables?|covariates?)",
    ),
    _frame(
        "serial",
        "impute",
        "dependent_imputation",
        "validation",
        r"(?P<s>autocorrelation)[^.]{0,29}(?P<v>makes? it plausible)[^.]{0,31}(?P<o>imputation)",
    ),
    _frame(
        "informed",
        "cost",
        "dealer_asymmetry",
        "measurement",
        r"(?P<o>losses they expect)[^.]{0,25}(?P<v>from trading with) (?P<s>well.informed traders)",
    ),
    _frame(
        "spread",
        "cost",
        "measure",
        "measurement",
        r"(?P<s>bid[–−-]ask spread)[^.]{0,37}(?P<v>reflects?|represents?|measures?|"
        r"is (?:a measure of|part of))[^.]{0,17}(?P<o>trad(?:ing|e) costs?|cost of immediacy)",
    ),
    _frame(
        "sentiment",
        "reversal",
        "sentiment_contrarian",
        "validation",
        r"(?P<s>market sentiment) (?P<v>is seen as|is used as) (?P<o>a contrarian indicator)",
    ),
    _frame(
        "value",
        "price",
        "expectation_asymmetry",
        "validation",
        r"(?P<v>deviation from expectations leads to) (?P<o>price movements)[^.]{0,36}"
        r"(?P<s>value[”\"]? stocks)[^.]{0,23}(?:unfavorable|less favorable)",
    ),
    _frame(
        "winner",
        "returns",
        "persist",
        "signal",
        r"(?P<s>(?:past|prior) winners?) (?:tend to )?(?P<v>continu(?:e|ed) "
        r"to)\s+(?P<o>outperform)",
    ),
    _frame(
        "winner",
        "returns",
        "persist",
        "signal",
        r"(?P<s>前期赢家|赢家组合|过去强势股).{0,12}(?P<v>继续|持续)(?P<o>跑赢|表现优异|获得超额收益)",
    ),
    _frame(
        "momentum",
        "earnings",
        "absent",
        "validation",
        r"(?P<o>控制.{0,9}(?:盈余动量|盈利能力)).{0,14}(?P<s>价格动量|动量)"
        r".{0,10}(?P<v>不再显著|不显著)",
    ),
    _frame(
        "momentum",
        "earnings",
        "absent",
        "validation",
        r"(?P<s>price momentum).{0,20}(?P<v>not significant|disappears?).{0,26}"
        r"(?P<o>controll\w* for (?:earnings momentum|profitability))",
    ),
    _frame(
        "reversal",
        "price",
        "reverse",
        "signal",
        r"(?P<o>股价|股票价格|stock prices?).{0,20}(?P<s>前期下跌|过度反应|earlier "
        r"(?:losses|declines))"
        r".{0,18}(?P<v>反弹|反转|回补|rebound\w*)",
    ),
    _frame(
        "idio",
        "expected",
        "paradox",
        "validation",
        r"(?P<s>特质性?波动率).{0,4}(?:和|与)(?P<o>预期收益率).{0,12}(?:应当?|应该)"
        r".{0,6}(?P<independent>独立)。\s*然而[^。]{0,65}(?P<v>负相关)",
        ("independent", "theoretical_independence"),
    ),
    _frame(
        "idio",
        "expected",
        "paradox",
        "validation",
        r"(?P<s>idiosyncratic (?:risk|volatility)).{0,25}(?:and|with) (?P<o>expected returns?)"
        r".{0,24}(?P<independent>independent|unrelated)\.\s*(?:however|yet|by contrast)"
        r"[^.!?]{0,80}(?P<v>negatively (?:related|associated|correlated))",
        ("independent", "theoretical_independence"),
    ),
    _frame(
        "vol",
        "expected",
        "gain_loss_flip",
        "validation",
        r"(?P<losses>浮亏)[^。]{0,90}(?P<s>波动率)(?:和|与)(?P<o>预期收益率)[^。]{0,12}"
        r"(?P<v>负相关)[;；][^。]{0,18}(?P<gains>浮盈)[^。]{0,95}(?P<positive>正相关)",
        ("losses", "losses"),
        ("gains", "gains"),
        ("positive", "opposite_direction"),
    ),
    _frame(
        "vol",
        "expected",
        "gain_loss_flip",
        "validation",
        r"(?P<losses>unrealized losses?)[^.;]{0,85}(?P<s>volatility) (?:and|with) "
        r"(?P<o>expected returns?)[^.;]{0,24}(?P<v>negatively related)[^.;]{0,32}"
        r"[.;]\s*(?:however|whereas|in contrast)[^.]{0,35}(?P<gains>unrealized gains?)"
        r"[^.]{0,85}(?P<positive>positive(?:ly)?)",
        ("losses", "losses"),
        ("gains", "gains"),
        ("positive", "opposite_direction"),
    ),
    _frame(
        "factor_vol",
        "crowding",
        "relative_forecast",
        "measurement",
        r"(?P<v>衡量)(?P<o>因子拥挤度)[^。]{0,42}。[^。]{0,42}(?:预测|预期)"
        r"[^。]{0,12}(?P<s>因子波动率)相对[^。]{0,10}(?P<market>市场波动率)[^。]{0,10}比",
        ("market", "market_vol"),
    ),
    _frame(
        "factor_vol",
        "crowding",
        "relative_forecast",
        "measurement",
        r"(?P<v>measur\w*|estimat\w*) (?P<o>factor crowding)[^.]{0,35}"
        r"(?:forecast|predicted)[^.]{0,15}(?P<s>factor volatility)[^.]{0,25}"
        r"(?:relative to|over|divided by) (?P<market>(?:forecast )?market volatility)",
        ("market", "market_vol"),
    ),
    _frame(
        "optimize",
        "weights",
        "sensitive",
        "construction",
        r"(?P<s>均值[—–\- ]+方差(?:最)?优化)[^。]{0,75}。"
        r"(?:然而[，,])?这种方法[^。]{0,13}(?P<o>最优投资组合)[^。]{0,25}(?P<v>敏感)",
    ),
    _frame(
        "optimize",
        "weights",
        "sensitive",
        "construction",
        r"(?P<s>均值[—–\- ]+方差(?:最)?优化)[^。]{0,65}(?P<v>敏感|细微.{0,18}变化)"
        r"[^。]{0,18}(?P<o>权重)",
    ),
    _frame(
        "optimize",
        "weights",
        "sensitive",
        "construction",
        r"(?P<s>mean[-– ]variance optimiz\w*)[^.]{0,65}(?P<o>weights?)[^.]{0,25}"
        r"(?P<v>sensitive|unstable)",
    ),
    _frame(
        "risk_parity",
        "risk_share",
        "equal_risk",
        "construction",
        r"(?P<s>风险平价)[^。]{0,43}(?P<o>风险贡献)(?P<v>相等|相同|均等)",
    ),
    _frame(
        "risk_parity",
        "risk_share",
        "equal_risk",
        "construction",
        r"(?P<s>risk parity)[^.]{0,42}(?P<v>equalizes?|equal) (?P<o>risk contributions?|"
        r"risk shares?)",
    ),
    _frame(
        "inverse_vol",
        "risk_parity",
        "conditional_equal",
        "construction",
        r"(?P<equal_corr>相关系数相等|相关性一致|相关系数相同)[^。]{0,8}"
        r"(?P<s>波动率倒数加权)(?P<v>等同于|等价于)(?P<o>风险平价)",
        ("equal_corr", "equal_corr"),
    ),
    _frame(
        "inverse_vol",
        "risk_parity",
        "conditional_equal",
        "construction",
        r"(?P<s>inverse[- ]volatility weight\w*)[^.]{0,26}(?P<v>equivalent|equal)"
        r"(?: to)? (?P<o>risk parity)[^.]{0,28}(?P<equal_corr>(?:equal|constant) "
        r"(?:pairwise )?correlations)",
        ("equal_corr", "equal_corr"),
    ),
    _frame(
        "informed",
        "momentum",
        "informed_branch",
        "validation",
        r"(?P<s>知情交易概率较[高大])[^。]{0,12}(?P<o>动量)[^。]{0,10}"
        r"(?P<v>优异|显著)[^。]{0,16}(?P<low>知情交易概率较[低小])[^。]{0,16}(?P<absent>没有明显)[^。]{0,8}持续性",
        ("s", "informed_high"),
        ("low", "informed_low"),
        ("absent", "no_continuation"),
    ),
    _frame(
        "volume",
        "price",
        "volume_decline",
        "measurement",
        r"(?P<o>价格下跌|股价下跌)[^。]{0,12}(?P<s>成交量)[^。]{0,9}(?P<v>没有萎缩|不萎缩|不减)"
        r"[^。]{0,20}(?:看跌|偏空|走弱)",
    ),
    _frame(
        "volume",
        "price",
        "volume_decline",
        "measurement",
        r"(?P<o>falling prices?|prices? (?:falls?|declines?))[^.]{0,26}(?P<s>volume)"
        r"[^.]{0,14}(?P<v>does not (?:fall|shrink)|fails to (?:contract|decline))[^.]{0,35}bearish",
    ),
    _frame(
        "boot",
        "serial",
        "preserve",
        "validation",
        r"(?P<s>blocks? of (?:observations|data)|block bootstrap|连续区块|区块自助)"
        r"[^。.!?;]{0,62}(?P<v>preserv\w*|retain\w*|保留|保持)[^。.!?;]{0,35}"
        r"(?P<o>(?:serial )?dependence|相关结构|序列相关|时间依赖)",
    ),
    _frame(
        "informed",
        "spread",
        "explain",
        "measurement",
        r"(?P<o>(?:bid[- ]ask )?spread)[^.]{0,20}(?P<v>arises? from|accounts? for|reflects?)"
        r"[^.]{0,15}(?P<s>asymmetric information|adverse selection)",
    ),
    _frame(
        "impact",
        "liquidity",
        "measure",
        "measurement",
        r"(?P<s>单位成交(?:量|金额|额)[^。;；]{0,20}价格(?:变动|变化|冲击|反应))[^。;；]{0,30}"
        r"(?P<v>衡量|反映|度量|指标)[^。;；]{0,10}(?P<o>流动性)",
    ),
    _frame(
        "impact",
        "liquidity",
        "measure",
        "measurement",
        r"(?P<o>流动性)[^。;；]{0,15}(?P<v>度量|衡量|指标)[^。;；]{0,23}"
        r"(?P<s>单位成交(?:量|金额|额)[^。;；]{0,20}价格(?:变动|变化|冲击|反应))",
    ),
    _frame(
        "turnover",
        "liquidity",
        "fail",
        "measurement",
        r"(?P<s>换手率)[^。;；]{0,22}(?P<v>无法|不能|不足以|不再适合)[^。;；]{0,18}(?P<o>流动性)",
    ),
    _frame(
        "spread",
        "cost",
        "reflect",
        "measurement",
        r"(?P<s>买卖[价差]{1,2}|报价价差)(?:越[大小宽窄]|扩大时)[^。;；]{0,15}"
        r"(?P<o>成交成本|交易成本)(?P<v>越[高低大小]|增加|下降)",
    ),
    _frame(
        "amount",
        "impact",
        "impact_ratio",
        "measurement",
        r"(?P<s>单位成交额|单位成交金额|per (?:unit of )?(?:traded value|dollar volume))"
        r".{0,12}(?P<o>价格[变位][动化移]|股价变动|price mov\w*|price change)"
        r".{0,16}(?P<v>衡量流动性|衡量非流动性|流动性指标|measures? illiquidity)",
    ),
    _frame(
        "vol",
        "formation",
        "allocate_low_vol",
        "construction",
        r"(?P<v>买入|持有|buying|holding|selecting)\s*"
        r"(?P<s>低波动(?:率)?股(?:票)?|low[- ]volatility stocks?)"
        r"[^。.!?;]{0,30}(?P<o>组合|portfolios?)",
    ),
    _frame(
        "small",
        "large",
        "size_compare",
        "signal",
        r"(?P<s>小市值股票|小盘股)[^。.!?;]{0,12}(?P<v>比)\s*"
        r"(?P<o>大市值股票|大盘股)[^。.!?;]{0,12}更好",
    ),
    _frame(
        "small",
        "large",
        "size_compare",
        "signal",
        r"(?P<s>small[- ]cap stocks?|smaller firms?)\s*(?P<v>outperform\w*)\s*"
        r"(?P<o>large[- ]cap stocks?|larger firms?)",
    ),
    _frame(
        "size",
        "formation",
        "size_groups",
        "construction",
        r"(?P<v>按(?:照)?|sort\w* (?:the )?stocks? by)\s*(?P<s>(?:总)?市值|market capitalization)"
        r"[^。.!?;]{0,22}(?P<o>分为|分组|划分|排序|groups?)",
    ),
    _frame(
        "large",
        "small",
        "lead_lag",
        "validation",
        r"(?P<o>small(?:er)?[- ](?:stocks?|firms?))[^.]{0,40}(?P<v>past returns of|"
        r"lagged returns of)"
        r" (?P<s>larger (?:stocks?|firms?))[^.]{0,34}(?:not vice versa|not the reverse)",
    ),
    _frame(
        "large",
        "small",
        "lead_lag",
        "validation",
        r"(?P<s>大市值股票的过去收益|大盘股的早期收益)[^。]{0,12}(?P<v>领先|预测)"
        r"[^。]{0,13}(?P<o>小盘股|小市值股票)[^。]{0,20}(?:反之不成立|反过来并不)",
    ),
    _frame(
        "sort",
        "factor_returns",
        "set",
        "construction",
        r"(?P<s>排序法)[^。;；]{0,16}(?P<v>构建|计算)[^。;；]{0,24}(?P<o>因子收益率)",
    ),
    _frame(
        "sort",
        "factor_returns",
        "set",
        "construction",
        r"(?P<v>用|通过|采用|使用)(?P<s>(?:投资)?组合排序法|排序法)[^。;；]{0,33}"
        r"(?P<o>因子投资组合|计算(?:其|因子)收益率|因子收益率)",
    ),
    _frame(
        "sort",
        "exposure",
        "sort_contamination",
        "validation",
        r"(?P<s>排序法)[^。;；]{0,14}(?P<v>无法完全剔除|不能消除)[^。;；]{0,45}"
        r"(?P<o>其他因子.{0,6}暴露|因子间的相互影响)",
    ),
    _frame(
        "cross_reg",
        "factor_returns",
        "measure",
        "measurement",
        r"(?P<s>截面回归)[^。;；]{0,26}(?P<v>计算|估计|得到)[^。;；]{0,16}"
        r"(?P<o>因子收益率|因子预期收益|异象收益率|因子溢价)",
    ),
    _frame(
        "cross_reg",
        "factor_returns",
        "cross_loadings",
        "measurement",
        r"(?P<s>截面回归)[^。;；]{0,32}(?P<exposure>因子暴露)[^。;；]{0,12}"
        r"(?P<v>解释变量)[^。;；]{0,24}(?P<o>个股超额收益|资产收益)",
        ("exposure", "exposure"),
    ),
    _frame(
        "time_reg",
        "exposure",
        "measure",
        "measurement",
        r"(?P<s>时序回归|时间序列回归)[^。;；]{0,10}(?P<v>估计|确定|测算|求出|得到|计算)"
        r"[^。;；]{0,20}(?P<o>因子暴露|因子上的暴露|(?:市场)?β|在因子上的暴露)",
    ),
    _frame(
        "time_reg",
        "market_residual",
        "alpha_intercept",
        "measurement",
        r"(?P<s>时序回归|时间序列回归)[^。;；]{0,15}(?P<v>截距)[^。;；]{0,16}"
        r"(?P<o>定价误差|与市场因子无关)",
    ),
    _frame(
        "beta",
        "market_residual",
        "market_removal",
        "measurement",
        r"(?P<s>对市场组合(?:的)?超额收益)[^。;；]{0,12}(?P<v>回归)[^。;；]{0,18}"
        r"(?P<o>与市场因子无关|定价误差)",
    ),
    _frame(
        "robust_error",
        "error",
        "serial_inference",
        "validation",
        r"(?P<o>标准误)[^。;；]{0,30}(?P<s>Newey[–—\- ]+West)[^。;；]{0,9}(?P<v>调整|修正)",
    ),
    _frame(
        "serial",
        "error",
        "fail",
        "validation",
        r"(?P<s>自相关性?|异方差)[^。;；]{0,22}(?P<o>标准误)[^。;；]{0,10}"
        r"(?P<v>不准确|有偏|失真)",
    ),
    _frame(
        "orthogonalize",
        "factor_returns",
        "factor_residual",
        "measurement",
        r"(?P<s>正交化)[^。;；]{0,45}(?P<o>因子)[^。;；]{0,23}(?P<v>回归.{0,14}残差|残差)",
    ),
    _frame(
        "cov",
        "risk",
        "joint_risk",
        "risk_control",
        r"(?P<o>投资组合的波动率|组合波动率|组合方差|portfolio variance)"
        r"[^。.!?;]{0,21}(?P<w>权重|weights?)[^。.!?;]{0,41}"
        r"(?P<s>协方差|covariances?)[^。.!?;]{0,8}(?P<v>决定|计算|determined)",
        ("w", "weights"),
    ),
    _frame(
        "shrink",
        "idio",
        "shrink_residual",
        "measurement",
        r"(?P<s>贝叶斯收缩|收缩估计)[^。;；]{0,31}(?P<v>估计|估算|降低)[^。;；]{0,20}"
        r"(?P<o>特质性波动率|残差波动率)",
    ),
    _frame(
        "industry",
        "exposure",
        "industry_control",
        "risk_control",
        r"(?P<v>控制|消除|剔除|降低)(?P<s>行业(?:暴露|敞口|影响))[^。;；]{0,20}"
        r"(?P<o>组合|因子|选股|个股收益)",
    ),
    _frame(
        "market_neutral",
        "long_short",
        "neutral_capital",
        "construction",
        r"(?P<s>资金中性)[^。;；]{0,20}(?P<o>做多)[^。;；]{0,30}"
        r"(?P<v>做空同样金额|等额做空|做空等额)",
    ),
    _frame(
        "index_lag",
        "cov",
        "lag_covariance",
        "risk_control",
        r"(?P<s>indexing variable|return.related index)[^.]{0,45}(?P<v>prior to|earlier than)"
        r"[^.]{0,25}(?P<o>covariance matrix estimation)",
    ),
    _frame(
        "serial",
        "impute",
        "dependent_imputation",
        "validation",
        r"(?P<s>autocorrel\w*)[^.]{0,45}(?P<v>plausib\w*|permit\w*|allow\w*|makes? sense)"
        r"[^.]{0,20}(?P<o>imput\w*|fill\w* missing)",
    ),
    _frame(
        "confound",
        "causal",
        "invalid_instrument",
        "validation",
        r"(?P<o>instrumental variables?|instrument)[^.]{0,31}(?P<v>correlated with)"
        r"[^.]{0,18}(?P<s>error term|omitted variables?|unobservables?)",
    ),
    _frame(
        "sentiment",
        "sentiment",
        "survey_measure",
        "measurement",
        r"(?P<s>survey(?:s| responses?)?|investors intelligence)[^.]{0,42}"
        r"(?P<v>comput\w*|compil\w*|measur\w*)[^.]{0,20}(?P<o>sentiment (?:index|indicator))",
    ),
    _frame(
        "history_position",
        "current_position",
        "position_smoothing",
        "risk_control",
        r"(?P<s>historical positions?)[^.]{0,57}(?P<v>smooth\w*)[^.]{0,43}"
        r"(?P<o>current positions?|present positions?)",
    ),
    _frame(
        "purge",
        "validation_leak",
        "purge_overlap",
        "validation",
        r"(?P<s>purg\w*|remove\w*)[^.]{0,45}(?P<o>overlap\w*)[^.]{0,45}"
        r"(?P<v>test (?:set|labels?)|validation set)",
    ),
    _frame(
        "dimension",
        "exposure",
        "reduce_dimension",
        "measurement",
        r"(?P<s>principal components?|主成分)[^。.!?;]{0,37}(?P<v>reduc\w*|降低)"
        r"[^。.!?;]{0,15}(?P<o>dimensionality|维数|维度)",
    ),
    _frame(
        "armax",
        "external",
        "add_external",
        "measurement",
        r"(?P<s>ARMAX)[^.]{0,45}(?P<v>includes?|adds?|incorporates?)"
        r"[^.]{0,24}(?P<o>exogenous (?:variables?|covariates?)|external predictors?)",
    ),
    _frame(
        "equal_weight",
        "long_short",
        "set",
        "construction",
        r"(?P<o>多[、,]?空两[头端]|多头和空头)[^。;；]{0,29}(?P<s>等权重?)(?P<v>配置|加权)",
    ),
    _frame(
        "cap_weight",
        "weights",
        "set",
        "construction",
        r"(?P<v>以|按)(?P<s>市值)[^。;；]{0,15}(?P<o>权重)",
    ),
    _frame(
        "cap_weight",
        "weights",
        "set",
        "construction",
        r"(?P<v>按(?:照)?)\s*(?P<s>(?:总)?市值加权)\s*(?P<o>配置|组合|确定权重)",
    ),
    _frame(
        "cap_weight",
        "weights",
        "cap_weighted_groups",
        "construction",
        r"(?P<o>每组中的股票)[^。;；]{0,8}(?P<v>按)(?P<s>市值加权)",
    ),
    _frame(
        "cost",
        "returns",
        "erode_after_cost",
        "risk_control",
        r"(?:忽略|没有对)(?P<s>交易(?:费用|成本))[^。;；]{0,32}(?P<v>高估)"
        r"[^。;；]{0,14}(?P<o>因子收益率|收益率|回报)",
    ),
    _frame(
        "rebalance",
        "cost",
        "turnover_cost",
        "risk_control",
        r"(?P<s>减少(?:再平衡|调仓)|降低(?:换仓|再平衡|组合换手)|limiting portfolio turnover)"
        r"[^。.!?;]{0,25}(?P<v>降低|限制|控制|reduces?|limits?)[^。.!?;]{0,10}"
        r"(?P<o>交易成本|trading costs?)",
    ),
)
