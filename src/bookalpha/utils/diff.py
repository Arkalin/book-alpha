"""Compare parent and candidate factor code."""

from __future__ import annotations

from difflib import unified_diff


def compute_code_diff(
    old_code: str, new_code: str, *, fromfile: str = "parent.py", tofile: str = "candidate.py"
) -> str:
    """Return a unified diff of the two code strings."""
    if old_code == new_code:
        return ""

    return "\n".join(
        unified_diff(
            old_code.splitlines(),
            new_code.splitlines(),
            fromfile=fromfile,
            tofile=tofile,
            lineterm="",
        )
    )
