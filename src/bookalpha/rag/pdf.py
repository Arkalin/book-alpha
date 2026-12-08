"""Physical PDF pages from bounded, local Poppler and macOS Vision tools."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import selectors
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

OCR_RULE_VERSION = "vision-v1"
_HELPER = Path(__file__).resolve().parents[3] / "scripts" / "vision_ocr.swift"
_MAX_OUTPUT = 64 * 1024 * 1024


@dataclass
class PhysicalPDF:
    pages: list[str]
    outline: dict[int, str]
    failed_pages: dict[int, str] = field(default_factory=dict)
    warnings: dict[int, str] = field(default_factory=dict)
    cache_hits: int = 0
    settings: dict[str, Any] = field(default_factory=dict)

    def chapter(self, page: int) -> str:
        start = max((p for p in self.outline if p <= page), default=None)
        if start is not None:
            return self.outline[start]
        first = (page - 1) // 20 * 20 + 1
        last = min(first + 19, len(self.pages), min(self.outline, default=len(self.pages) + 1) - 1)
        return f"Physical pages {first}-{last} (not a source chapter)"

    def markdown(self) -> str:
        blocks = []
        previous = None
        for page, text in enumerate(self.pages, 1):
            chapter = self.chapter(page)
            if chapter != previous:
                blocks.append("# " + chapter)
                previous = chapter
            blocks.append(f"<!-- page: {page} -->")
            # Literal PDF lines must not manufacture structure in the Markdown API.
            blocks.append(re.sub(r"(?m)^(\s*)(?=#|<!--|\x60{3}|~{3})", r"\1\\", text))
        return "\n\n".join(blocks)


def _command(
    argv: list[str], *, timeout: int = 180, max_output: int = _MAX_OUTPUT
) -> tuple[bytes, bytes]:
    deadline = monotonic() + timeout
    with (
        subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "LC_ALL": "C"}
        ) as proc,
        selectors.DefaultSelector() as selector,
    ):
        assert proc.stdout is not None and proc.stderr is not None
        selector.register(proc.stdout, selectors.EVENT_READ, bytearray())
        selector.register(proc.stderr, selectors.EVENT_READ, bytearray())
        output = selector.get_key(proc.stdout).data
        errors = selector.get_key(proc.stderr).data
        try:
            while selector.get_map():
                ready = selector.select(max(0, deadline - monotonic()))
                if not ready or monotonic() >= deadline:
                    raise TimeoutError(f"{argv[0]} exceeded its deadline")
                for key, _ in ready:
                    block = os.read(key.fd, 65536)
                    if not block:
                        selector.unregister(key.fd)
                    else:
                        key.data.extend(block)
                        if len(output) + len(errors) > max_output:
                            raise ValueError(f"{argv[0]} exceeded its output limit")
            if proc.wait(timeout=max(0, deadline - monotonic())):
                raise ValueError(f"{argv[0]} exited unsuccessfully")
        finally:
            if proc.poll() is None:
                proc.kill()
        return bytes(output), bytes(errors)


def _page_count(path: Path) -> int:
    output, _ = _command(["pdfinfo", str(path)], max_output=1024 * 1024)
    if not re.search(rb"(?mi)^Encrypted:\s+no\s*$", output):
        raise ValueError("PDF encryption status is not unencrypted")
    pages = re.search(rb"(?mi)^Pages:\s+(\d+)\s*$", output)
    if pages is None or not 1 <= int(pages[1]) <= 100_000:
        raise ValueError("Invalid PDF physical page count")
    return int(pages[1])


def _outline(path: Path, pages: int, *, helper: list[str] | None = None) -> dict[int, str]:
    if platform.system() != "Darwin":
        return {}
    try:
        output, _ = _command([*(helper or ["swift", str(_HELPER)]), "outline", str(path)])
        rows = json.loads(output)
        result: dict[int, str] = {}
        for row in rows:
            page = row["page"]
            title = " ".join(row["title"].split())
            if type(page) is int and 1 <= page <= pages and 0 < len(title) <= 240:
                # One physical page may contain many child bookmarks. Keep the broadest.
                result.setdefault(page, title)
        return result
    except (OSError, ValueError, TypeError, KeyError, TimeoutError, subprocess.TimeoutExpired):
        return {}


def load_poppler(path: Path) -> PhysicalPDF:
    path = path.resolve(strict=True)
    count = _page_count(path)
    output, stderr = _command(["pdftotext", "-enc", "UTF-8", "-eol", "unix", str(path), "-"])
    pages = output.decode().split("\f")
    if len(pages) == count + 1 and pages[-1] == "":
        pages.pop()
    if len(pages) != count:
        raise ValueError(f"Expected {count} physical PDF pages, got {len(pages)}")
    warnings = {0: "Poppler reported a document diagnostic"} if stderr.strip() else {}
    return PhysicalPDF(pages, _outline(path, count), warnings=warnings)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def private_cache(path: Path) -> Path:
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    info = path.stat()
    if path.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError(f"Cache must be private (mode 0700): {path}")
    return path


def save_private_json(path: Path, data: Any) -> None:
    staged = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            staged = Path(tmp.name)
            json.dump(data, tmp, ensure_ascii=False)
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


class OCRPage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str
    confidence: float = Field(ge=0, le=1)


def load_vision_ocr(
    path: Path,
    *,
    cache_dir: Path,
    languages: str,
    dpi: int = 180,
    retry_dpi: int = 270,
) -> PhysicalPDF:
    if platform.system() != "Darwin":
        raise RuntimeError("Vision OCR requires macOS")
    path = path.resolve(strict=True)
    if languages not in {"zh-Hans,en-US", "en-US"} or not 96 <= dpi < retry_dpi <= 300:
        raise ValueError("Unsupported Vision OCR languages or DPI")
    count = _page_count(path)
    source = sha256_file(path)
    location = private_cache(private_cache(cache_dir) / source)
    with TemporaryDirectory(prefix="bookalpha-vision-") as directory:
        tmp = Path(directory)
        binary = str(tmp / "ocr")
        _command(["swiftc", str(_HELPER), "-o", binary])
        output, _ = _command([binary, "revision"], max_output=1024)
        revision = int(output)
        settings = {
            "source_sha256": source,
            "os_version": platform.mac_ver()[0],
            "vision_revision": revision,
            "languages": languages,
            "rule_version": OCR_RULE_VERSION,
            "helper_sha256": sha256_file(_HELPER),
            "render_dpis": [dpi, retry_dpi],
        }
        result = PhysicalPDF(
            ["" for _ in range(count)], _outline(path, count, helper=[binary]), settings=settings
        )
        image = tmp / "page.png"
        for page in range(1, count + 1):
            attempts = []
            for renderer, resolution in (("pdftoppm", dpi), ("pdftocairo", retry_dpi)):
                key = json.dumps([settings, page, renderer, resolution], sort_keys=True).encode()
                cached = location / (hashlib.sha256(key).hexdigest() + ".json")
                attempts.append((renderer, resolution, cached))
            ready = False
            for renderer, _, cached in attempts:
                try:
                    row = OCRPage.model_validate_json(cached.read_bytes())
                except (ValueError, FileNotFoundError):
                    continue
                if row.text or renderer == "pdftocairo":
                    result.pages[page - 1] = row.text
                    result.cache_hits += 1
                    if renderer == "pdftocairo":
                        result.warnings[page] = "Used cached alternate high-DPI renderer"
                    ready = True
                    break
            if ready:
                continue
            for renderer, resolution, cached in attempts:
                try:
                    row = _recognize(path, page, image, binary, renderer, resolution, languages)
                except (OSError, TimeoutError, ValueError, subprocess.TimeoutExpired) as exc:
                    msg = str(exc) if type(exc) is ValueError else type(exc).__name__
                    reason = f"{renderer}: {msg}"
                    result.warnings[page] = "; ".join(
                        filter(None, (result.warnings.get(page), reason))
                    )
                    result.failed_pages[page] = reason
                    # Persist failure diagnostics, not a reusable failed result.
                    save_private_json(cached.with_suffix(".failure"), reason)
                    continue
                save_private_json(cached, row.model_dump(mode="json"))
                cached.with_suffix(".failure").unlink(missing_ok=True)
                # Try the higher resolution result for blank pages too. Blank isn't a failure
                # if both clean renders identify no text; coverage handles it explicitly.
                result.pages[page - 1] = row.text
                if row.text or renderer == "pdftocairo":
                    result.failed_pages.pop(page, None)
                    if renderer == "pdftocairo":
                        detail = result.warnings.get(page)
                        result.warnings[page] = (
                            f"{detail}; used alternate high-DPI renderer"
                            if detail
                            else "Used alternate high-DPI renderer"
                        )
                    break
        return result


def _recognize(
    path: Path, page: int, image: Path, binary: str, renderer: str, dpi: int, languages: str
) -> OCRPage:
    image.unlink(missing_ok=True)
    _, stderr = _command(
        [
            renderer,
            "-f",
            str(page),
            "-l",
            str(page),
            "-r",
            str(dpi),
            "-singlefile",
            "-gray",
            "-png",
            str(path),
            str(image.with_suffix("")),
        ],
        timeout=60,
        max_output=1024 * 1024,
    )
    if b"jbig2" in stderr.lower():
        raise ValueError("JBIG2 renderer diagnostic")
    output, _ = _command([binary, "recognize", str(image), languages], timeout=90)
    return OCRPage.model_validate_json(output)
