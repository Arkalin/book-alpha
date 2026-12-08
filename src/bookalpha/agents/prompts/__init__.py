"""Load versioned agent instructions from packaged Markdown resources."""

from __future__ import annotations

from importlib import resources
from typing import Final

SUPPORTED_ROLES: Final[tuple[str, ...]] = ("researcher", "critic", "coder", "diagnostician")
SUPPORTED_VERSIONS: Final[tuple[str, ...]] = ("v1",)


def get_role_prompt(role: str, *, version: str = "v1") -> str:
    """Return the UTF-8 prompt for a supported role and version."""
    normalized_role = role.strip().lower()
    normalized_version = version.strip().lower()
    if normalized_role not in SUPPORTED_ROLES:
        raise ValueError(
            f"Unsupported role {role!r}. Supported roles: {', '.join(SUPPORTED_ROLES)}"
        )
    if normalized_version not in SUPPORTED_VERSIONS:
        raise ValueError(
            f"Unsupported version {version!r}. Supported versions: {', '.join(SUPPORTED_VERSIONS)}"
        )
    return (
        resources.files("bookalpha.agents.prompts")
        .joinpath(normalized_version, f"{normalized_role}.md")
        .read_text(encoding="utf-8")
    )
