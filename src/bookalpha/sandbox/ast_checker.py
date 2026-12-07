"""Interface for static checks on factor code."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bookalpha.schemas import ASTMetrics


def check_factor_ast(
    code: str, *, parent_code: str | None = None, source_formula_ast: str | None = None
) -> ASTMetrics:
    raise NotImplementedError(
        "bookalpha.sandbox.ast_checker.check_factor_ast is not implemented yet (planned for M3)."
    )
