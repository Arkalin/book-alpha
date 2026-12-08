"""Physical PDF pages from bounded, local Poppler and macOS Vision tools."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import selectors
import signal
import subprocess
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event
from time import monotonic
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

OCR_RULE_VERSION = "vision-v1"
_HELPER = Path(__file__).resolve().parents[3] / "scripts" / "vision_ocr.swift"
# The image recognition path is unchanged from vision-v1. Preserve its exact
# pre-PDFKit cache identity; native rendering has a separate, live helper digest.
_IMAGE_HELPER_SHA256 = "c08cbef4c6867f8795b1e22eb7853d00d1800d93e8e0cdf3b6d5a254864d958d"
_NATIVE_DPI = 270
_NATIVE_WARNING = "Used macOS PDFKit native renderer"
_MAX_OUTPUT = 64 * 1024 * 1024
_OCR_STOP: ContextVar[Event | None] = ContextVar("ocr_stop", default=None)


class _OCRCancelled(Exception):
    pass


def _check_cancel(stop: Event | None) -> None:
    if stop is not None and stop.is_set():
        raise _OCRCancelled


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
    stop = _OCR_STOP.get()
    _check_cancel(stop)
    with (
        subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "LC_ALL": "C"},
            start_new_session=True,
        ) as proc,
        selectors.DefaultSelector() as selector,
    ):
        assert proc.stdout is not None and proc.stderr is not None
        selector.register(proc.stdout, selectors.EVENT_READ, bytearray())
        selector.register(proc.stderr, selectors.EVENT_READ, bytearray())
        output = selector.get_key(proc.stdout).data
        errors = selector.get_key(proc.stderr).data
        completed = False
        try:
            while selector.get_map():
                _check_cancel(stop)
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"{argv[0]} exceeded its deadline")
                ready = selector.select(remaining if stop is None else min(remaining, 0.1))
                for key, _ in ready:
                    block = os.read(key.fd, 65536)
                    if not block:
                        selector.unregister(key.fd)
                    else:
                        key.data.extend(block)
                        if len(output) + len(errors) > max_output:
                            raise ValueError(f"{argv[0]} exceeded its output limit")
            while True:
                _check_cancel(stop)
                remaining = max(0, deadline - monotonic())
                try:
                    status = proc.wait(timeout=remaining if stop is None else min(remaining, 0.1))
                except subprocess.TimeoutExpired:
                    if monotonic() >= deadline:
                        raise
                    continue
                if status:
                    raise ValueError(f"{argv[0]} exited unsuccessfully")
                completed = True
                break
        finally:
            if not completed:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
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


@dataclass
class _PageResult:
    text: str = ""
    warnings: str = ""
    failure: str = ""
    cache_hit: bool = False


def _vision_page(
    path: Path,
    page: int,
    binary: str,
    location: Path,
    settings: dict[str, Any],
    stop: Event | None,
    native_helper_sha256: str,
) -> _PageResult:
    _check_cancel(stop)
    attempts = []
    for renderer, dpi in zip(("pdftoppm", "pdftocairo"), settings["render_dpis"], strict=True):
        key = json.dumps([settings, page, renderer, dpi], sort_keys=True).encode()
        attempts.append((renderer, dpi, location / (hashlib.sha256(key).hexdigest() + ".json")))
    native_key = json.dumps(
        [settings, page, "pdfkit", _NATIVE_DPI, native_helper_sha256], sort_keys=True
    ).encode()
    attempts.append(
        ("pdfkit", _NATIVE_DPI, location / (hashlib.sha256(native_key).hexdigest() + ".json"))
    )
    fallback_warning = {
        "pdftocairo": "Used alternate high-DPI renderer",
        "pdfkit": _NATIVE_WARNING,
    }
    for renderer, _, cached in attempts:
        try:
            row = OCRPage.model_validate_json(cached.read_bytes())
        except (ValueError, FileNotFoundError):
            continue
        if row.text or renderer != "pdftoppm":
            warning = (
                "Used cached alternate high-DPI renderer"
                if renderer == "pdftocairo"
                else fallback_warning.get(renderer, "")
            )
            return _PageResult(row.text, warnings=warning, cache_hit=True)

    result = _PageResult()
    token = _OCR_STOP.set(stop)
    try:
        with TemporaryDirectory(prefix=f"page-{page}-", dir=Path(binary).parent) as directory:
            image = Path(directory) / "page.png"
            for renderer, dpi, cached in attempts:
                _check_cancel(stop)
                try:
                    row = _recognize(
                        path, page, image, binary, renderer, dpi, settings["languages"]
                    )
                except (OSError, TimeoutError, ValueError, subprocess.TimeoutExpired) as exc:
                    msg = str(exc) if type(exc) is ValueError else type(exc).__name__
                    result.failure = f"{renderer}: {msg}"
                    result.warnings = "; ".join(filter(None, (result.warnings, result.failure)))
                    save_private_json(cached.with_suffix(".failure"), result.failure)
                    continue
                save_private_json(cached, row.model_dump(mode="json"))
                cached.with_suffix(".failure").unlink(missing_ok=True)
                result.text = row.text
                # Try high DPI for clean blank pages as well as renderer failures.
                if row.text or renderer != "pdftoppm":
                    result.failure = ""
                    if fallback := fallback_warning.get(renderer):
                        result.warnings = "; ".join(filter(None, (result.warnings, fallback)))
                    break
    finally:
        _OCR_STOP.reset(token)
    return result


def load_vision_ocr(
    path: Path,
    *,
    cache_dir: Path,
    languages: str,
    dpi: int = 180,
    retry_dpi: int = 270,
    ocr_workers: int = 1,
) -> PhysicalPDF:
    if platform.system() != "Darwin":
        raise RuntimeError("Vision OCR requires macOS")
    path = path.resolve(strict=True)
    if languages not in {"zh-Hans,en-US", "en-US"} or not 96 <= dpi < retry_dpi <= 300:
        raise ValueError("Unsupported Vision OCR languages or DPI")
    if type(ocr_workers) is not int or not 1 <= ocr_workers <= 2:
        raise ValueError("Vision OCR supports one or two page workers")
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
            "helper_sha256": _IMAGE_HELPER_SHA256,
            "render_dpis": [dpi, retry_dpi],
        }
        result = PhysicalPDF(
            ["" for _ in range(count)], _outline(path, count, helper=[binary]), settings=settings
        )
        native_helper_sha256 = sha256_file(_HELPER)

        def collect(page: int, row: _PageResult) -> None:
            result.pages[page - 1] = row.text
            result.cache_hits += row.cache_hit
            if row.warnings:
                result.warnings[page] = row.warnings
            if row.failure:
                result.failed_pages[page] = row.failure

        if ocr_workers == 1:
            for page in range(1, count + 1):
                collect(
                    page,
                    _vision_page(
                        path, page, binary, location, settings, None, native_helper_sha256
                    ),
                )
        else:
            stop = Event()
            completed: dict[int, _PageResult] = {}
            with ThreadPoolExecutor(max_workers=ocr_workers) as pool:
                pending: dict[Future[_PageResult], int] = {}

                def receive() -> None:
                    ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in ready:
                        completed[pending.pop(future)] = future.result()

                try:
                    for page in range(1, count + 1):
                        future = pool.submit(
                            _vision_page,
                            path,
                            page,
                            binary,
                            location,
                            settings,
                            stop,
                            native_helper_sha256,
                        )
                        pending[future] = page
                        if len(pending) == ocr_workers:
                            receive()
                    while pending:
                        receive()
                finally:
                    stop.set()
            for page in range(1, count + 1):
                collect(page, completed[page])
        return result


def _recognize(
    path: Path, page: int, image: Path, binary: str, renderer: str, dpi: int, languages: str
) -> OCRPage:
    if renderer == "pdfkit":
        output, _ = _command(
            [binary, "recognize-pdf", str(path), str(page), str(dpi), languages], timeout=150
        )
        return OCRPage.model_validate_json(output)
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
