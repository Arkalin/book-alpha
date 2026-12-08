"""Static capability checks; unsupported syntax is rejected with a useful reason.

Prefer quant_ops. Pandas reductions need a proven date-group or security-local
trailing window; imports alone never authorize a library's I/O/reflection APIs.
Code, comparison trees and history inference have explicit size/depth bounds.
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, NoReturn

from bookalpha.schemas import AVAILABLE_FIELDS, ASTMetrics

from .quant_ops import CS_OPERATORS, TS_OPERATORS

MAX_SOURCE = 65536
MAX_NODES = 10000
MAX_DEPTH = 100
MAX_ANALYSIS_STEPS = 20000
MAX_ANALYSIS_SECONDS = 1.0
IMPORTS = frozenset({"numpy", "pandas", "scipy.stats", "math", "bookalpha.sandbox.quant_ops"})
MODULE_MEMBERS = {
    "numpy": frozenset(
        {
            "abs",
            "absolute",
            "sign",
            "sqrt",
            "log",
            "log1p",
            "exp",
            "expm1",
            "maximum",
            "minimum",
            "where",
            "clip",
            "isfinite",
            "isnan",
            "nan",
            "inf",
        }
    ),
    "pandas": frozenset({"Series", "DataFrame", "isna", "notna"}),
    "math": frozenset({"sqrt", "log", "log1p", "exp", "expm1", "fabs", "isfinite", "pi", "e"}),
    "scipy.stats": frozenset({"norm"}),
    "bookalpha.sandbox.quant_ops": frozenset((*TS_OPERATORS, *CS_OPERATORS)),
}
ELEMENTWISE = frozenset(
    {
        "abs",
        "clip",
        "where",
        "mask",
        "fillna",
        "isna",
        "notna",
        "replace",
        "astype",
        "pow",
        "add",
        "sub",
        "mul",
        "div",
        "copy",
        "isin",
        "round",
    }
)
REDUCTIONS = frozenset(
    {
        "mean",
        "std",
        "sum",
        "min",
        "max",
        "median",
        "rank",
        "quantile",
        "skew",
        "kurt",
        "count",
        "cov",
        "corr",
    }
)
BUILTINS = frozenset({"abs", "min", "max", "len", "float", "int", "bool", "round"})


@dataclass(frozen=True)
class _Value:
    kind: str = "scalar"
    history: int | None = 0
    literal: Any = None


def _parse(code: str, mode: str = "exec") -> ast.AST:
    if len(code.encode()) > MAX_SOURCE:
        raise ValueError("Code exceeds 64 KiB")
    tree = ast.parse(code, mode=mode)
    queue: list[tuple[ast.AST, int]] = [(tree, 1)]
    count = 0
    while queue:
        node, depth = queue.pop()
        count += 1
        if count > MAX_NODES or depth > MAX_DEPTH:
            raise ValueError("AST exceeds size/depth limit")
        queue.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return tree


def _static_int(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _static_int(node.operand)
        return None if val is None else (-val if isinstance(node.op, ast.USub) else val)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        a, b = _static_int(node.left), _static_int(node.right)
        if a is not None and b is not None and abs(a) < 100000 and abs(b) < 100000:
            return (
                a + b
                if isinstance(node.op, ast.Add)
                else a - b
                if isinstance(node.op, ast.Sub)
                else a * b
            )
    return None


def _max_history(values: list[_Value]) -> int | None:
    return (
        None
        if any(v.history is None for v in values)
        else max((int(v.history) for v in values if v.history is not None), default=0)
    )


class _Policy:
    def __init__(self, tree: ast.Module, deadline: float) -> None:
        self.env: dict[str, _Value] = {}
        self.functions: dict[str, ast.FunctionDef] = {}
        self.call_stack: set[str] = set()
        self.violations: list[str] = []
        self.tree = tree
        self.deadline = deadline
        self.steps = 0

    def spend(self) -> None:
        self.steps += 1
        if self.steps > MAX_ANALYSIS_STEPS:
            raise ValueError("Static analysis work budget exceeded")
        if time.monotonic() >= self.deadline:
            raise ValueError("Static analysis deadline exceeded")

    def fail(self, node: ast.AST, message: str) -> NoReturn:
        raise ValueError(f"line {getattr(node, 'lineno', 0)}: {message}")

    def import_node(self, node: ast.Import | ast.ImportFrom) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in IMPORTS or ("." in alias.name and not alias.asname):
                    self.fail(node, "Use an approved exact import with an explicit alias")
                self.bind(alias.asname or alias.name, _Value("module:" + alias.name), node)
        else:
            if node.level or node.module not in IMPORTS | {"bookalpha.sandbox"}:
                self.fail(node, "Import is not approved")
            for alias in node.names:
                if node.module == "bookalpha.sandbox" and alias.name == "quant_ops":
                    value = _Value("module:bookalpha.sandbox.quant_ops")
                elif alias.name in MODULE_MEMBERS.get(node.module or "", ()):
                    value = _Value("member:" + str(node.module) + ":" + alias.name)
                else:
                    self.fail(node, "Imported member is not approved")
                self.bind(alias.asname or alias.name, value, node)

    def bind(self, name: str, value: _Value, node: ast.AST) -> None:
        if name.startswith("_") or name in BUILTINS or name in {"compute_factor", "__builtins__"}:
            self.fail(node, "Reserved or private name")
        if name in self.env and self.env[name].kind.startswith(("module:", "member:")):
            self.fail(node, "Imported capability cannot be rebound")
        self.env[name] = value

    def check(self) -> int:
        for node in self.tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.import_node(node)
            elif isinstance(node, ast.FunctionDef):
                if (
                    node.name.startswith("_")
                    or node.name in self.functions
                    or node.name in self.env
                ):
                    self.fail(node, "Duplicate or reserved function name")
                if node.decorator_list or node.args.defaults or node.args.kw_defaults:
                    self.fail(node, "Decorators and default argument expressions are not supported")
                if (
                    node.args.vararg
                    or node.args.kwarg
                    or node.args.kwonlyargs
                    or node.args.posonlyargs
                ):
                    self.fail(node, "Use simple positional function parameters")
                self.functions[node.name] = node
            else:
                self.fail(node, "Top-level code must be approved imports and functions only")
        entry = self.functions.get("compute_factor")
        if entry is None or len(entry.args.args) != 1 or entry.args.args[0].arg != "df":
            raise ValueError("Expected exactly compute_factor(df)")
        # Uncalled helper functions are checked too; there is no unreviewed executable body.
        for name, node in self.functions.items():
            if name != "compute_factor":
                self.function(name, [_Value("series") for _ in node.args.args])
        history = self.function("compute_factor", [_Value("frame")]).history
        return 0 if history is None else history

    def function(self, name: str, args: list[_Value]) -> _Value:
        self.spend()
        if name in self.call_stack:
            raise ValueError("Recursive functions are not supported")
        node = self.functions[name]
        if len(args) != len(node.args.args):
            self.fail(node, "Function argument count mismatch")
        old = self.env.copy()
        for param, value in zip(node.args.args, args, strict=True):
            if param.arg.startswith("_"):
                self.fail(node, "Private parameter")
            self.env[param.arg] = value
        self.call_stack.add(name)
        try:
            return self.statements(node.body)
        finally:
            self.env = old
            self.call_stack.remove(name)

    def statements(self, nodes: list[ast.stmt]) -> _Value:
        outputs = []
        for node in nodes:
            self.spend()
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.import_node(node)
            elif isinstance(node, ast.Assign):
                value = self.expr(node.value)
                if value.kind.startswith(("module:", "member:")) or value.kind == "callable":
                    self.fail(node, "Callable/module alias assignment is forbidden")
                for target in node.targets:
                    if not isinstance(target, ast.Name):
                        self.fail(node, "Only local variable assignment is supported")
                    self.bind(target.id, value, node)
            elif isinstance(node, ast.Return):
                outputs.append(self.expr(node.value))
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                pass  # function docstring
            elif isinstance(node, ast.If):
                self.expr(node.test)
                before = self.env.copy()
                left = self.statements(node.body)
                left_env = self.env.copy()
                self.env = before.copy()
                right = self.statements(node.orelse)
                for key, val in left_env.items():
                    if key in self.env and self.env[key] == val:
                        continue
                    self.env[key] = _Value("unknown", None)
                outputs.extend([left, right])
            else:
                self.fail(node, "Unsupported statement; use causal quant_ops expressions")
        return _Value("series", _max_history(outputs))

    def expr(self, node: ast.AST | None) -> _Value:
        self.spend()
        if node is None:
            return _Value()
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (str, int, float, bool, type(None))):
                self.fail(node, "Unsupported constant")
            return _Value(literal=node.value)
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                self.fail(node, "Private/reflection names are forbidden")
            if node.id in self.env:
                return self.env[node.id]
            if node.id in BUILTINS or node.id in self.functions:
                return _Value("callable", literal=node.id)
            self.fail(node, "Unknown name: " + node.id)
        if isinstance(node, (ast.BinOp, ast.Compare, ast.BoolOp, ast.UnaryOp, ast.IfExp)):
            if isinstance(node, ast.BinOp) and not isinstance(
                node.op,
                (
                    ast.Add,
                    ast.Sub,
                    ast.Mult,
                    ast.Div,
                    ast.FloorDiv,
                    ast.Mod,
                    ast.Pow,
                    ast.BitAnd,
                    ast.BitOr,
                    ast.BitXor,
                ),
            ):
                self.fail(
                    node, "Unsupported binary operator; whole-panel matrix products are forbidden"
                )
            children = [self.expr(x) for x in ast.iter_child_nodes(node) if isinstance(x, ast.expr)]
            if (
                isinstance(node, ast.Compare)
                and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops)
                and any(v.kind not in {"scalar", "sequence"} for v in children)
            ):
                self.fail(node, "Global panel membership can depend on future data availability")
            per_row = any(v.kind != "scalar" for v in children)
            boolean = isinstance(node, ast.Compare) or (
                isinstance(node, (ast.UnaryOp, ast.BinOp))
                and isinstance(node.op, (ast.Invert, ast.BitAnd, ast.BitOr, ast.BitXor))
                and all(v.kind == "mask" for v in children)
            )
            return _Value(
                "mask" if boolean and per_row else "series" if per_row else "scalar",
                _max_history(children),
            )
        if isinstance(node, (ast.List, ast.Tuple)):
            parts = [self.expr(x) for x in node.elts]
            return _Value("sequence", _max_history(parts), parts)
        if isinstance(node, ast.Slice):
            for endpoint in (node.lower, node.upper):
                if endpoint is not None:
                    self.expr(endpoint)
            step = _static_int(node.step) if node.step is not None else 1
            if step is None or step <= 0:
                self.fail(node, "Reverse/unresolved slice is forbidden")
            return _Value()
        if isinstance(node, ast.Subscript):
            obj = self.expr(node.value)
            self.expr(node.slice)
            if obj.kind == "frame" and isinstance(node.slice, ast.Constant):
                field = node.slice.value
                if field in AVAILABLE_FIELDS:
                    return _Value("mask" if field.startswith("is_") else "series", obj.history)
            self.fail(
                node,
                "Only literal feature-column selection is supported; "
                "use where/mask or quant_ops instead of row/scalar indexing",
            )
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                self.fail(node, "Private/dunder attributes are forbidden")
            obj = self.expr(node.value)
            if obj.kind.startswith("module:"):
                module = obj.kind[7:]
                if node.attr not in MODULE_MEMBERS.get(module, ()):
                    self.fail(node, "Unapproved library member: " + node.attr)
                if node.attr in {"nan", "inf", "pi", "e"}:
                    return _Value()
                return _Value("member:" + module + ":" + node.attr)
            if obj.kind == "member:scipy.stats:norm" and node.attr in {
                "cdf",
                "pdf",
                "logcdf",
                "logpdf",
            }:
                return _Value("member:normal:" + node.attr)
            if obj.kind == "frame" and node.attr in AVAILABLE_FIELDS:
                return _Value("mask" if node.attr.startswith("is_") else "series", obj.history)
            if node.attr == "index" and obj.kind in {"frame", "series", "mask"}:
                return _Value("index", obj.history)
            if node.attr == "name" and obj.kind in {"frame", "series", "mask"}:
                return _Value()
            self.fail(node, "Unapproved attribute or detached method: " + node.attr)
        if isinstance(node, ast.Call):
            return self.call(node)
        self.fail(node, "Unsupported expression: " + type(node).__name__)
        raise AssertionError("unreachable")

    def call(self, node: ast.Call) -> _Value:
        if any(k.arg is None for k in node.keywords) or any(
            isinstance(a, ast.Starred) for a in node.args
        ):
            self.fail(node, "Argument unpacking is forbidden")
        if isinstance(node.func, ast.Attribute) and not node.func.attr.startswith("_"):
            obj = self.expr(node.func.value)
            if not obj.kind.startswith(("module:", "member:")):
                return self.method(node, obj, node.func.attr)
        fn = self.expr(node.func)
        values = [self.expr(x) for x in node.args] + [self.expr(k.value) for k in node.keywords]
        history = _max_history(values)
        if fn.kind == "callable":
            name = fn.literal
            if name in self.functions:
                if node.keywords:
                    self.fail(node, "Helper calls require positional arguments")
                return self.function(name, values)
            if name in {"min", "max", "len", "float", "int", "bool"} and any(
                v.kind != "scalar" for v in values
            ):
                self.fail(node, "Global panel reductions are forbidden")
            return _Value(
                "series" if any(v.kind != "scalar" for v in values) else "scalar", history
            )
        if not fn.kind.startswith("member:"):
            self.fail(node, "Indirect function calls are forbidden")
        module, name = fn.kind[7:].rsplit(":", 1)
        if module == "math" and any(v.kind != "scalar" for v in values):
            self.fail(
                node, "Scalar math coercion of panel data is forbidden; use numpy or quant_ops"
            )
        if module == "bookalpha.sandbox.quant_ops":
            # The panel date ordinal has no delay/window argument or extra warmup.
            if name in TS_OPERATORS and name != "ts_trading_day_index":
                param = "d" if name in {"ts_delay", "ts_delta"} else "window"
                position = (
                    1
                    if name not in {"ts_corr", "ts_cov", "ts_beta", "ts_ols_resid", "frac_diff"}
                    else 2
                )
                period = self.argument(node, param, position)
                count = _static_int(period)
                if count is None or count < (0 if param == "d" else 1):
                    self.fail(
                        node, "Operator delay/window must be a proven nonnegative/positive integer"
                    )
                if history is not None:
                    history += count if param == "d" else count - 1
            return _Value("series", history)
        return _Value("series" if any(v.kind != "scalar" for v in values) else "scalar", history)

    @staticmethod
    def argument(node: ast.Call, name: str, position: int) -> ast.AST | None:
        return next(
            (k.value for k in node.keywords if k.arg == name),
            node.args[position] if len(node.args) > position else None,
        )

    def method(self, node: ast.Call, obj: _Value, name: str) -> _Value:
        if name in {"apply", "transform"} and obj.kind in {"cs_group", "ts_group"}:
            if len(node.args) != 1 or node.keywords:
                self.fail(node, "Use one checked transform callback")
            callback = node.args[0]
            if isinstance(callback, ast.Lambda) and len(callback.args.args) == 1:
                if callback.args.defaults or callback.args.kw_defaults:
                    self.fail(node, "Callback defaults are forbidden")
                old = self.env.copy()
                self.env[callback.args.args[0].arg] = _Value(
                    "ts_series" if obj.kind == "ts_group" else "cs_series", obj.history
                )
                try:
                    value = self.expr(callback.body)
                finally:
                    self.env = old
                return _Value("series", value.history)
            if (
                isinstance(callback, ast.Constant)
                and callback.value in REDUCTIONS
                and obj.kind == "cs_group"
            ):
                return _Value("series", obj.history)
            self.fail(node, "Callback must be a checked lambda or date-group reduction")
        values = [self.expr(x) for x in node.args] + [self.expr(k.value) for k in node.keywords]
        history = _max_history([obj, *values])
        if name == "get_level_values" and obj.kind == "index":
            if not node.args or not isinstance(node.args[0], ast.Constant):
                self.fail(node, "Index level must be a literal")
            level_name = node.args[0].value
            if level_name not in {"datetime", "instrument"}:
                self.fail(node, "Unknown index level")
            return _Value("date_key" if level_name == "datetime" else "instrument_key", history)
        if name == "groupby":
            level = self.argument(node, "level", 2)
            by = self.argument(node, "by", 0)
            if (
                level is not None
                and by is not None
                and not (isinstance(by, ast.Constant) and by.value is None)
            ):
                self.fail(node, "Do not combine level grouping with an unproven by mapping")
            if isinstance(level, ast.Constant) and level.value in {"datetime", "instrument"}:
                return _Value("cs_group" if level.value == "datetime" else "ts_group", history)
            grouping = self.expr(by) if by is not None else _Value()
            if grouping.kind == "date_key":
                return _Value("cs_group", history)
            if grouping.kind == "sequence" and any(v.kind == "date_key" for v in grouping.literal):
                return _Value("cs_group", history)
            self.fail(node, "Grouping must prove date-local or security-local provenance")
        if name in {"shift", "diff", "pct_change"}:
            if name == "pct_change":
                fill = self.argument(node, "fill_method", 1)
                if fill is not None and not (
                    isinstance(fill, ast.Constant) and fill.value in {None, "ffill", "pad"}
                ):
                    self.fail(node, "pct_change fill_method must be literal None/ffill/pad")
            period = self.argument(node, "periods", 0)
            count = 1 if period is None else _static_int(period)
            if count is None or count < 0 or obj.kind not in {"ts_series", "ts_group"}:
                self.fail(node, "Shift/diff needs proven nonnegative periods within a security")
            return _Value(
                "ts_series" if obj.kind == "ts_series" else "series",
                None if history is None else history + count,
            )
        if name in {"rolling", "ewm", "expanding"}:
            if obj.kind not in {"ts_series", "ts_group"}:
                self.fail(node, "Trailing windows must be inside a security group")
            param = "span" if name == "ewm" else "window" if name == "rolling" else "min_periods"
            period = self.argument(node, param, 0)
            count = 1 if name == "expanding" and period is None else _static_int(period)
            center = self.argument(node, "center", 2)
            if (
                count is None
                or count < 1
                or (
                    center is not None
                    and not (isinstance(center, ast.Constant) and center.value is False)
                )
            ):
                self.fail(node, "Window must be positive, trailing and statically known")
            return _Value("ts_window", None if history is None else history + count - 1)
        if name in REDUCTIONS:
            if obj.kind not in {"cs_group", "cs_series", "ts_window"}:
                self.fail(node, "Global panel reduction is forbidden; use quant_ops")
            return _Value("ts_series" if obj.kind == "ts_window" else "series", history)
        if name in ELEMENTWISE and obj.kind in {
            "frame",
            "series",
            "ts_series",
            "cs_series",
            "date_key",
            "mask",
        }:

            def literal_only(value: _Value) -> bool:
                return value.kind == "scalar" or (
                    value.kind == "sequence" and all(literal_only(v) for v in value.literal)
                )

            if name in {"isin", "replace"} and not all(literal_only(v) for v in values):
                self.fail(
                    node, "Membership/replacement values must be scalar constants, not panels"
                )
            if name in {"fillna", "replace"} and any(
                v.literal in {"bfill", "backfill"} for v in values if isinstance(v.literal, str)
            ):
                self.fail(node, "Backfill is a future dependency")
            if name in {"isna", "notna", "isin"}:
                return _Value("mask", history)
            if obj.kind == "date_key" and name != "copy":
                return _Value("series", history)
            return _Value("series" if obj.kind == "mask" and name != "copy" else obj.kind, history)
        self.fail(node, "Unapproved method: " + name)
        raise AssertionError("unreachable")


def _shape(tree: ast.AST, normalize: bool = False) -> tuple:
    if isinstance(tree, ast.Constant) and type(tree.value) in (float, int) and normalize:
        return ("Constant", "NUMBER")
    return (
        type(tree).__name__,
        tuple(
            (
                key,
                _shape(value, normalize)
                if isinstance(value, ast.AST)
                else tuple(_shape(v, normalize) if isinstance(v, ast.AST) else v for v in value)
                if isinstance(value, list)
                else value,
            )
            for key, value in ast.iter_fields(tree)
        ),
    )


def _distance(a: Any, b: Any) -> int:
    if a == b:
        return 0
    if isinstance(a, tuple) and isinstance(b, tuple):
        return sum(_distance(x, y) for x, y in zip_longest(a, b, fillvalue=None))
    return 1


def _analyze(
    code: str,
    parent_code: str | None = None,
    source_formula_ast: str | None = None,
    *,
    deadline: float | None = None,
) -> tuple[ASTMetrics, int]:
    metrics = ASTMetrics(passed=False, ast_nodes=0, max_depth=0, num_constants=0)
    history = 0
    deadline = min(
        deadline if deadline is not None else float("inf"), time.monotonic() + MAX_ANALYSIS_SECONDS
    )
    try:
        if time.monotonic() >= deadline:
            raise ValueError("Static analysis deadline exceeded")
        tree = _parse(code)
        nodes = list(ast.walk(tree))
        metrics.ast_nodes = len(nodes)
        stack = [(tree, 1)]
        while stack:
            node, depth = stack.pop()
            metrics.max_depth = max(metrics.max_depth, depth)
            stack.extend((x, depth + 1) for x in ast.iter_child_nodes(node))
        metrics.num_constants = sum(
            isinstance(n, ast.Constant) and type(n.value) in (int, float) for n in nodes
        )
        if parent_code is not None:
            parent = _parse(parent_code)
            metrics.edit_distance = _distance(_shape(tree), _shape(parent))
            metrics.constant_only_change = metrics.edit_distance > 0 and _shape(
                tree, True
            ) == _shape(parent, True)
        if source_formula_ast:
            try:
                source = _parse(source_formula_ast)
                metrics.ast_dist_to_source = _distance(_shape(tree), _shape(source))
            except (ValueError, SyntaxError, RecursionError):
                pass
        assert isinstance(tree, ast.Module)
        history = _Policy(tree, deadline).check()
        if time.monotonic() >= deadline:
            raise ValueError("Static analysis deadline exceeded")
        if metrics.constant_only_change:
            raise ValueError("Only numeric constants changed; revise the factor structure")
        metrics.passed = True
    except (ValueError, SyntaxError, RecursionError, MemoryError) as exc:
        metrics.violations = [str(exc)[:2000]]
    return metrics, history


def check_factor_ast(
    code: str, *, parent_code: str | None = None, source_formula_ast: str | None = None
) -> ASTMetrics:
    """Check supported causal code and measure its structure without executing it."""
    return _analyze(code, parent_code, source_formula_ast)[0]
