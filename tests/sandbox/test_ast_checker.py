"""Capability escapes, causal provenance and structural revision checks."""

import pytest

from bookalpha.sandbox.ast_checker import _analyze, check_factor_ast
from bookalpha.schemas import ASTMetrics

SPREAD = 'def compute_factor(df):\n    return df["close"]-df["vwap"]'


@pytest.mark.parametrize(
    "code",
    [
        SPREAD,
        (
            "from bookalpha.sandbox import quant_ops as ops\n"
            "def compute_factor(df):\n"
            "    return ops.ts_mean(df.close, 3)"
        ),
        "import numpy as np\ndef compute_factor(df):\n    return np.log(df.close)",
        (
            "import pandas as pd\n"
            "def compute_factor(df):\n"
            '    return df.close.groupby(level="datetime").rank(pct=True)'
        ),
        (
            "def compute_factor(df):\n"
            '    return df.close.groupby(level="instrument").transform('
            "lambda x: x.rolling(3).mean())"
        ),
        (
            "def compute_factor(df):\n"
            '    return df.close.groupby(level="instrument").shift(periods=1+1)'
        ),
        "def scale(x):\n    return x/2\ndef compute_factor(df):\n    return scale(df.close)",
    ],
)
def test_approved_programs(code):
    report = check_factor_ast(code)
    assert report.passed, report.violations
    assert report.ast_nodes > 0 and report.max_depth > 0
    assert ASTMetrics.model_validate_json(report.model_dump_json()) == report


@pytest.mark.parametrize(
    "expression",
    [
        "df.close.shift(-1)",
        "df.close.shift(periods=-1)",
        'df.close.groupby(level="instrument").shift(-1)',
        'df.close.groupby(level="instrument").shift(len(df.close))',
        "df.close.bfill()",
        'df.close.fillna(method="backfill")',
        "df.close.rolling(3,center=True).mean()",
        'df.close.groupby(level="instrument").transform(lambda x: x.rolling(3,center=True).mean())',
        "df.close.mean()",
        'df.close.groupby(level="instrument").mean()',
        "df.close[::-1]",
        "df.close.iloc[-1]",
        'getattr(df,"close")',
        "df.__class__",
        'df.close.to_pickle("bad")',
        'pd.read_csv("bad")',
        'np.load("bad",allow_pickle=True)',
        'np.ctypeslib.load_library("bad",".")',
        'pd.eval("bad")',
        'df.close.groupby(level="datetime").ngroup()',
        "df.industry.cat.codes",
        "pd.factorize(df.index.get_level_values('datetime'))",
        "np.mean(df.close)",
        'open("bad")',
        '__import__("os")',
        "globals()",
        'eval("bad")',
        "df.attrs",
        'df["next_open_limit_up"]',
    ],
)
def test_forbidden_capabilities(expression):
    code = (
        "import numpy as np\nimport pandas as pd\ndef compute_factor(df):\n    return " + expression
    )
    report = check_factor_ast(code)
    assert not report.passed, expression
    assert report.violations


@pytest.mark.parametrize(
    "code",
    [
        "import os\n" + SPREAD,
        "from numpy import load\n" + SPREAD,
        "x=1\n" + SPREAD,
        '@print("side effect")\n' + SPREAD,
        'def compute_factor(df=open("bad")):\n    return df.close',
        "def compute_factor(df):\n    f=df.close.mean\n    return f()",
        "def compute_factor(df):\n    while True:\n        pass",
        'def compute_factor(df):\n    raise NotImplementedError("Missing panel operators")',
        "def compute_factor(df):\n    df.close=1\n    return df.close",
        "def compute_factor(df):\n    return compute_factor(df)",
        'def hidden(x):\n    return open("bad")\n' + SPREAD,
        "import numpy as np\ndef compute_factor(df):\n    np=1\n    return df.close",
        "def compute_factor(df):\n    return df.close\ndef compute_factor(df):\n    return df.open",
    ],
)
def test_unsafe_statements(code):
    assert not check_factor_ast(code).passed


def test_metrics_and_history():
    parent = (
        "from bookalpha.sandbox import quant_ops as ops\n"
        "def compute_factor(df):\n"
        "    return ops.ts_mean(df.close,3)"
    )
    child = parent.replace(",3)", ",5)")
    report = check_factor_ast(child, parent_code=parent)
    assert not report.passed and report.constant_only_change and report.edit_distance > 0
    assert check_factor_ast(parent, parent_code=parent).passed
    changed = parent.replace("df.close", "df.close-df.open")
    report = check_factor_ast(changed, parent_code=parent, source_formula_ast=parent)
    assert report.passed and report.edit_distance > 0 and report.ast_dist_to_source > 0
    assert check_factor_ast(SPREAD, source_formula_ast="\\frac{a}{b}").ast_dist_to_source is None
    nested = parent.replace("ops.ts_mean(df.close,3)", "ops.ts_delay(ops.ts_mean(df.close,3),2)")
    assert _analyze(nested)[1] == 4
    assert _analyze(parent)[1] == 2
    assert not check_factor_ast("#" + "x" * 65536).passed
    assert not check_factor_ast("def compute_factor(:").passed


@pytest.mark.parametrize(
    ("expression", "history"),
    [
        ("ts_trading_day_index(df.close)", 0),
        ("ts_trading_day_index(s=df.close)", 0),
        ("df.close.where(ts_delta(ts_trading_day_index(df.close), 1) == 1)", 1),
        ("cs_median(ts_delta(df.close, 3)) + cs_group_median(df.close, df.industry)", 3),
    ],
)
def test_panel_clock_and_median_history(expression, history):
    code = (
        "from bookalpha.sandbox.quant_ops import ts_trading_day_index, ts_delta, "
        "cs_median, cs_group_median\n"
        "def compute_factor(df):\n"
        f"    return {expression}"
    )
    report, inferred = _analyze(code)
    assert report.passed, report.violations
    assert inferred == history


@pytest.mark.parametrize(
    "expression",
    [
        "df.close[-1]",
        "df.close[0]",
        'df.close.loc[("2023-12-29", "S00")]',
        'df.index.get_level_values("datetime")[-1]',
        'df.close.replace(0,method="bfill")',
    ],
)
def test_scalar_time_lookup_and_replace_backfill_rejected(expression):
    code = "def compute_factor(df):\n    return " + expression
    assert not check_factor_ast(code).passed


@pytest.mark.parametrize(
    "selection",
    [
        "df.close.where(df.close>df.open, -df.close)",
        "df.close.mask((df.close<df.open)|df.is_suspended, -df.close)",
        'df.close.where(df.industry.isin(["A","B"]), -df.close)',
    ],
)
def test_causal_row_mask_transforms_remain_supported(selection):
    code = "def compute_factor(df):\n    return " + selection
    report = check_factor_ast(code)
    assert report.passed, report.violations


def test_guarded_future_lookup_outside_dynamic_sample_is_rejected():
    code = (
        "def compute_factor(df):\n"
        '    if "2023-12-29" in df.index.get_level_values("datetime"):\n'
        '        return df.close + df.volume*df.close.loc[("2023-12-29","S00")]\n'
        "    return df.close\n"
    )
    assert not check_factor_ast(code).passed


@pytest.mark.parametrize(
    "expression",
    [
        "float(df.close)",
        "int(df.close)",
        "math.sqrt(df.close)",
        "df.close.isin(df.high)",
        "df.close.replace(df.high, 0)",
        "df.close.loc[df.close>df.open]",
    ],
)
def test_global_membership_scalar_coercion_and_row_extraction_rejected(expression):
    code = "import math\ndef compute_factor(df):\n    return " + expression
    assert not check_factor_ast(code).passed


def test_future_availability_branch_without_scalar_lookup_is_rejected():
    code = (
        "def compute_factor(df):\n"
        '    if "2023-12-29" in df.index.get_level_values("datetime"):\n'
        "        return df.close-df.open\n"
        "    return df.close\n"
    )
    assert not check_factor_ast(code).passed


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        pytest.param("len(df)", "Global", id="s002-panel-length"),
        pytest.param('df.close.unstack("instrument")', "unstack", id="s002-wide-reindex"),
        pytest.param("np.full(5, 0.0)", "full", id="s003-allocation"),
        pytest.param("df.close.loc[~df.is_suspended]", "loc", id="s003-loc"),
        pytest.param("df[~df.is_suspended]", "literal feature-column", id="s003-filter"),
        pytest.param(
            '{day: i for i, day in enumerate(df.index.get_level_values("datetime"))}',
            "DictComp",
            id="s004-date-to-position",
        ),
        pytest.param("df.close.dropna()", "dropna", id="s005-compress-history"),
        pytest.param("df.sort_index()", "sort_index", id="s005-sort"),
    ],
)
def test_event_recipe_shortcuts_remain_disallowed(expression, reason):
    report = check_factor_ast(
        "import numpy as np\ndef compute_factor(df):\n    return " + expression
    )
    assert not report.passed and reason.lower() in report.violations[0].lower()
