"""M3 public operator registry and calling conventions."""

from inspect import Parameter, signature

import pytest

TS_OPERATOR_NAMES = (
    "ts_trading_day_index",
    "ts_delay",
    "ts_delta",
    "ts_mean",
    "ts_std",
    "ts_rank",
    "ts_zscore",
    "ts_corr",
    "ts_cov",
    "ts_beta",
    "ts_skew",
    "ts_kurt",
    "ts_decay_linear",
    "ts_ema",
    "ts_ols_resid",
    "ts_max",
    "ts_min",
    "ts_argmax",
    "frac_diff",
)

CS_OPERATOR_NAMES = (
    "cs_rank",
    "cs_zscore",
    "cs_demean",
    "cs_median",
    "cs_weighted_mean",
    "cs_winsorize_mad",
    "cs_group_demean",
    "cs_group_median",
    "cs_group_weighted_mean",
    "cs_group_rank",
    "cs_neutralize",
    "cs_resid",
)


def test_quant_operator_registries() -> None:
    from bookalpha.sandbox.quant_ops import CS_OPERATORS, TS_OPERATORS

    assert set(TS_OPERATORS) >= set(TS_OPERATOR_NAMES)
    assert set(CS_OPERATORS) >= set(CS_OPERATOR_NAMES)


@pytest.mark.parametrize("name", TS_OPERATOR_NAMES + CS_OPERATOR_NAMES)
def test_quant_operator_is_exported(name: str) -> None:
    from bookalpha.sandbox import quant_ops

    assert name in quant_ops.__all__
    operator = getattr(quant_ops, name)
    assert callable(operator)


@pytest.mark.parametrize(
    ("name", "parameter_names", "defaults"),
    [
        ("ts_trading_day_index", ("s",), {}),
        ("ts_delay", ("s", "d"), {}),
        ("ts_delta", ("s", "d"), {}),
        ("ts_beta", ("y", "x", "window"), {}),
        ("frac_diff", ("s", "d", "window"), {}),
        ("cs_median", ("s",), {}),
        ("cs_weighted_mean", ("s", "weight"), {}),
        ("cs_winsorize_mad", ("s", "n"), {"n": 3.0}),
        ("cs_group_demean", ("s", "industry"), {}),
        ("cs_group_median", ("s", "group"), {}),
        ("cs_group_weighted_mean", ("s", "industry", "weight"), {}),
        ("cs_group_rank", ("s", "industry"), {}),
        (
            "cs_neutralize",
            ("s", "industry", "log_mcap", "extra_exposures"),
            {"extra_exposures": None},
        ),
        ("cs_resid", ("y", "x"), {}),
    ],
)
def test_quant_operator_signature(
    name: str, parameter_names: tuple[str, ...], defaults: dict[str, object]
) -> None:
    from bookalpha.sandbox import quant_ops

    parameters = signature(getattr(quant_ops, name)).parameters
    assert tuple(parameters) == parameter_names
    actual_defaults = {
        key: p.default for key, p in parameters.items() if p.default is not Parameter.empty
    }
    assert actual_defaults == defaults
