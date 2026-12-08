"""Trusted disposable interpreter. This module alone executes reviewed factor code."""

from __future__ import annotations
import __future__

import builtins
import importlib
import json
import math
import resource
import sys
import traceback
from types import ModuleType
from typing import Any

from bookalpha.sandbox._protocol import MAX_PAYLOAD, decode_frame, dumps, encode_signal
from bookalpha.sandbox.ast_checker import BUILTINS, IMPORTS, check_factor_ast


def _limits(memory_mb: int, cpu_seconds: int) -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_PAYLOAD, MAX_PAYLOAD))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    if sys.platform.startswith("linux"):
        limit = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    elif sys.platform != "darwin":
        raise RuntimeError("UnsupportedPlatform: generated code requires Linux or macOS")


def _namespace() -> dict[str, Any]:
    modules = {name: importlib.import_module(name) for name in IMPORTS}

    def controlled_import(
        name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0
    ) -> ModuleType:
        if level:
            raise ImportError("Relative imports are forbidden")
        if name == "bookalpha.sandbox" and tuple(fromlist) == ("quant_ops",):
            return importlib.import_module(name)
        if name not in modules:
            raise ImportError("Unapproved import")
        return modules[name] if fromlist else importlib.import_module(name.split(".")[0])

    allowed = {name: getattr(builtins, name) for name in BUILTINS}
    allowed["__import__"] = controlled_import
    return {"__builtins__": allowed, "__name__": "factor"}


def main() -> None:
    response: dict[str, Any]
    try:
        raw = sys.stdin.buffer.read(MAX_PAYLOAD + 1)
        if len(raw) > MAX_PAYLOAD:
            raise ValueError("Oversized worker input")
        payload = json.loads(raw)
        report = check_factor_ast(payload["code"])
        if not report.passed:
            raise ValueError("AST: " + "; ".join(report.violations))
        namespace = _namespace()
        _limits(int(payload["memory_mb"]), max(1, math.ceil(payload["cpu_seconds"])))
        frame = decode_frame(payload["frame"])
        exec(
            compile(
                payload["code"], "<factor>", "exec", flags=__future__.annotations.compiler_flag
            ),
            namespace,
        )
        signal = namespace["compute_factor"](frame)
        response = {"ok": True, "values": encode_signal(signal, frame.index)}
    except BaseException as exc:
        response = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:2000],
            "traceback": traceback.format_exc(limit=6)[-6000:],
        }
    sys.stdout.buffer.write(dumps(response))


if __name__ == "__main__":
    main()
