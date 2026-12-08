"""Load versioned agent instructions from packaged Markdown resources."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Final

SUPPORTED_ROLES: Final[tuple[str, ...]] = ("researcher", "critic", "coder", "diagnostician")
SUPPORTED_VERSIONS: Final[tuple[str, ...]] = ("v1",)


def snapshot_prompts(run_dir: Path, *, resume: bool) -> None:
    """Keep the actual role instructions, not just a mutable version label."""
    directory = run_dir / "prompts" / "v1"
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    for role in SUPPORTED_ROLES:
        path = directory / f"{role}.md"
        source = get_role_prompt(role)
        if resume:
            if not path.is_file() or path.read_text(encoding="utf-8") != source:
                raise ValueError(
                    f"Cannot resume: missing or changed prompt {role}. "
                    "Use the original prompt bundle, or start a new experiment."
                )
        else:
            path.write_text(source, encoding="utf-8")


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
