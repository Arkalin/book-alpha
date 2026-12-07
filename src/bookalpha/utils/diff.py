"""Interface for comparing parent and candidate factor code."""

from __future__ import annotations


def compute_code_diff(
    old_code: str, new_code: str, *, fromfile: str = "parent.py", tofile: str = "candidate.py"
) -> str:
    raise NotImplementedError(
        "bookalpha.utils.diff.compute_code_diff is not implemented yet (planned for M4)."
    )
