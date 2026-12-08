"""Synthetic physical pages and isolated local OCR verification."""

import hashlib
import json
import platform
import shutil
import sys
from threading import Event
from time import monotonic

import pytest

from bookalpha.config import load_rag_config
from bookalpha.rag import pdf
from bookalpha.rag.parsing import parse_book_pdf, passages


def make_pdf(path, texts):
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count %d /Kids [%s] >>"
        % (len(texts), b" ".join(b"%d 0 R" % (4 + 2 * i) for i in range(len(texts)))),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, lines in enumerate(texts):
        data = (
            b"BT /F1 24 Tf 60 700 Td "
            + b" 0 -35 Td ".join(b"(" + line.encode("ascii") + b") Tj" for line in lines)
            + b" ET"
        )
        objects.extend(
            [
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (5 + 2 * i),
                b"<< /Length %d >>\nstream\n%s\nendstream" % (len(data), data),
            ]
        )
    result = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(result))
        result.extend(b"%d 0 obj\n%s\nendobj\n" % (i, obj))
    xref = len(result)
    result.extend(b"xref\n0 %d\n0000000000 65535 f \n" % len(offsets))
    for offset in offsets[1:]:
        result.extend(b"%010d 00000 n \n" % offset)
    result.extend(
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(offsets), xref)
    )
    path.write_bytes(result)


def test_poppler_keeps_blank_physical_pages_and_cannot_be_spoofed(tmp_path, monkeypatch):
    path = tmp_path / "Synthetic PDF.pdf"
    make_pdf(
        path,
        [
            ["# Untrusted heading", "<!-- page: 91 -->", "Physical page one."],
            [],
            ["Physical page three."],
            [],
        ],
    )
    if not shutil.which("pdfinfo") or not shutil.which("pdftotext"):
        pytest.skip("Poppler CLI is not installed")
    monkeypatch.setattr(pdf, "_outline", lambda *args: {3: "Real bookmark"})
    parsed = pdf.load_poppler(path)
    assert len(parsed.pages) == 4
    assert parsed.pages[1] == parsed.pages[3] == ""
    assert parsed.chapter(1).startswith("Physical pages 1-2")
    assert parsed.chapter(3) == "Real bookmark"
    markdown = parse_book_pdf(path, backend="poppler")
    assert "\\# Untrusted heading" in markdown and "\\<!-- page: 91 -->" in markdown
    content = list(passages(markdown, load_rag_config("configs/rag.yaml").chunking))
    assert [p for _, p, _ in content] == [1, 3]


@pytest.mark.parametrize("output", [b"Encrypted: yes\nPages: 2\n", b"Encrypted: no\nPages: x\n"])
def test_pdfinfo_fails_closed(tmp_path, monkeypatch, output):
    path = tmp_path / "invalid.pdf"
    path.touch()
    monkeypatch.setattr(pdf, "_command", lambda *args, **kwargs: (output, b""))
    with pytest.raises(ValueError, match="encryption|page count"):
        pdf.load_poppler(path)


def test_vision_recovers_only_failed_pages_and_keeps_renderer_diagnostics(tmp_path, monkeypatch):
    source = tmp_path / "mock.pdf"
    source.touch()
    monkeypatch.setattr(pdf.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(pdf, "_page_count", lambda source: 2)
    monkeypatch.setattr(pdf, "_outline", lambda *args, **kwargs: {})
    monkeypatch.setattr(pdf, "_command", lambda *args, **kwargs: (b"3\n", b""))
    attempted = []
    fail_alternate = True

    def recognize(path, page, image, binary, renderer, dpi, languages):
        attempted.append((page, renderer, dpi))
        if page == 2 and (renderer == "pdftoppm" or fail_alternate):
            raise ValueError("JBIG2 renderer diagnostic")
        return pdf.OCRPage(text=f"Synthetic page {page}.", confidence=0.8)

    monkeypatch.setattr(pdf, "_recognize", recognize)
    opts = {"cache_dir": tmp_path / "private", "languages": "zh-Hans,en-US"}
    first = pdf.load_vision_ocr(source, **opts)
    assert first.pages == ["Synthetic page 1.", ""]
    assert first.failed_pages.keys() == {2} and "JBIG2" in first.warnings[2]
    fail_alternate = False
    attempted.clear()
    second = pdf.load_vision_ocr(source, **opts)
    assert second.pages == ["Synthetic page 1.", "Synthetic page 2."]
    assert not second.failed_pages and "JBIG2" in second.warnings[2]
    assert attempted == [(2, "pdftoppm", 180), (2, "pdftocairo", 270)]
    attempted.clear()
    third = pdf.load_vision_ocr(source, **opts)
    assert third.pages == second.pages and third.cache_hits == 2 and not attempted
    assert all(p.stat().st_mode & 0o077 == 0 for p in opts["cache_dir"].rglob("*"))


def test_native_fallback_reuses_old_cache_keys_without_rerendering(tmp_path, monkeypatch):
    source = tmp_path / "mock.pdf"
    source.touch()
    monkeypatch.setattr(pdf.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(pdf.platform, "mac_ver", lambda: ("15.0", (), ""))
    monkeypatch.setattr(pdf, "_page_count", lambda _: 3)
    monkeypatch.setattr(pdf, "_outline", lambda *a, **k: {})
    monkeypatch.setattr(pdf, "_command", lambda *a, **k: (b"3\n", b""))
    source_sha = pdf.sha256_file(source)
    root = pdf.private_cache(tmp_path / "cache")
    location = pdf.private_cache(root / source_sha)
    legacy_settings = {
        "source_sha256": source_sha,
        "os_version": "15.0",
        "vision_revision": 3,
        "languages": "zh-Hans,en-US",
        "rule_version": "vision-v1",
        "helper_sha256": "c08cbef4c6867f8795b1e22eb7853d00d1800d93e8e0cdf3b6d5a254864d958d",
        "render_dpis": [180, 270],
    }
    previous = {}
    for page, renderer, dpi in ((1, "pdftoppm", 180), (2, "pdftocairo", 270)):
        key = json.dumps([legacy_settings, page, renderer, dpi], sort_keys=True).encode()
        entry = location / (hashlib.sha256(key).hexdigest() + ".json")
        pdf.save_private_json(entry, {"text": f"Cached page {page}", "confidence": 0.8})
        previous[entry] = (entry.read_bytes(), entry.stat().st_mtime_ns)
    attempted = []

    def recognize(path, page, image, binary, renderer, dpi, languages):
        assert page == 3 and languages == "zh-Hans,en-US"
        attempted.append((renderer, dpi))
        if renderer != "pdfkit":
            raise ValueError("JBIG2 renderer diagnostic")
        return pdf.OCRPage(text="Native page 3", confidence=0.9)

    monkeypatch.setattr(pdf, "_recognize", recognize)
    opts = {"cache_dir": root, "languages": "zh-Hans,en-US", "ocr_workers": 2}
    first = pdf.load_vision_ocr(source, **opts)
    assert first.pages == ["Cached page 1", "Cached page 2", "Native page 3"]
    assert attempted == [("pdftoppm", 180), ("pdftocairo", 270), ("pdfkit", 270)]
    assert first.cache_hits == 2 and first.failed_pages == {}
    assert first.warnings[3].count("JBIG2") == 2
    assert first.warnings[3].endswith("Used macOS PDFKit native renderer")
    attempted.clear()
    replayed = pdf.load_vision_ocr(source, **opts)
    assert replayed.cache_hits == 3 and replayed.pages == first.pages and not attempted
    assert replayed.warnings[3] == "Used macOS PDFKit native renderer"
    assert all((p.read_bytes(), p.stat().st_mtime_ns) == prior for p, prior in previous.items())


@pytest.mark.skipif(
    platform.system() != "Darwin"
    or not all(shutil.which(tool) for tool in ("swiftc", "pdfinfo", "pdftoppm", "pdftocairo")),
    reason="requires native macOS Vision/Swift and Poppler",
)
@pytest.mark.parametrize("force_native", [False, True])
def test_real_vision_ocr_on_synthetic_two_page_pdf(tmp_path, monkeypatch, force_native):
    source = tmp_path / "synthetic.pdf"
    make_pdf(source, [["Synthesized receipt"], ["Artificial inventory"]])
    if force_native:
        command = pdf._command

        def fail_poppler(argv, **kwargs):
            if argv[0] in {"pdftoppm", "pdftocairo"}:
                return b"", b"JBIG2 synthetic diagnostic"
            return command(argv, **kwargs)

        monkeypatch.setattr(pdf, "_command", fail_poppler)
    options = {"cache_dir": tmp_path / "cache", "languages": "en-US"}
    initial = pdf.load_vision_ocr(source, **options, ocr_workers=2)
    assert not initial.failed_pages and initial.cache_hits == 0
    assert "receipt" in initial.pages[0].lower() and "inventory" in initial.pages[1].lower()
    if force_native:
        assert initial.warnings.keys() == {1, 2}
        assert all("PDFKit native renderer" in warning for warning in initial.warnings.values())
    cached = pdf.load_vision_ocr(source, **options)
    assert cached.cache_hits == 2 and cached.pages == initial.pages


def test_two_workers_are_isolated_and_assemble_physical_order(tmp_path, monkeypatch):
    source = tmp_path / "mock.pdf"
    source.touch()
    monkeypatch.setattr(pdf.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(pdf, "_page_count", lambda *a: 3)
    monkeypatch.setattr(pdf, "_outline", lambda *a, **k: {})
    monkeypatch.setattr(pdf, "_command", lambda *a, **k: (b"3\n", b""))
    second_done = Event()
    parallel = True
    completed = []
    directories = {}

    def recognize(path, page, image, binary, renderer, dpi, languages):
        directories.setdefault(page, image.parent)
        assert directories[page] == image.parent
        image.write_text(str(page))
        if page == 2 and renderer == "pdftoppm":
            raise ValueError("JBIG2")
        if page == 1 and parallel:
            assert second_done.wait(3)
        assert image.read_text() == str(page)
        completed.append(page)
        if page == 2:
            second_done.set()
        return pdf.OCRPage(text=f"Page {page}", confidence=0.9)

    monkeypatch.setattr(pdf, "_recognize", recognize)
    opts = {"cache_dir": tmp_path / "two", "languages": "en-US"}
    two = pdf.load_vision_ocr(source, **opts, ocr_workers=2)
    assert completed.index(2) < completed.index(1)
    assert len(set(directories.values())) == 3
    assert not any(p.exists() for p in directories.values())
    assert two.pages == ["Page 1", "Page 2", "Page 3"] and two.failed_pages == {}
    assert "JBIG2" in two.warnings[2]
    serial_warm = pdf.load_vision_ocr(source, **opts)
    assert serial_warm.settings == two.settings
    assert serial_warm.cache_hits == 3 and serial_warm.pages == two.pages
    parallel = False
    directories.clear()
    serial_cold = pdf.load_vision_ocr(source, cache_dir=tmp_path / "one", languages="en-US")
    assert serial_cold == two


def test_interrupt_cancels_subprocess_and_cleans_page_directory(tmp_path, monkeypatch):
    source = tmp_path / "mock.pdf"
    source.touch()
    monkeypatch.setattr(pdf.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(pdf, "_page_count", lambda *a: 2)
    monkeypatch.setattr(pdf, "_outline", lambda *a, **k: {})
    command = pdf._command
    monkeypatch.setattr(pdf, "_command", lambda *a, **k: (b"3\n", b""))
    started = Event()
    worker_directories = []
    popen = pdf.subprocess.Popen

    def start_process(*args, **kwargs):
        child = popen(*args, **kwargs)
        started.set()
        return child

    monkeypatch.setattr(pdf.subprocess, "Popen", start_process)

    def recognize(path, page, image, binary, renderer, dpi, languages):
        worker_directories.append(image.parent)
        command([sys.executable, "-c", "import time; time.sleep(60)"])
        pytest.fail("Cancellation should stop the subprocess")

    def interrupt(*args, **kwargs):
        assert started.wait(3)
        raise KeyboardInterrupt

    monkeypatch.setattr(pdf, "_recognize", recognize)
    monkeypatch.setattr(pdf, "wait", interrupt)
    begin = monotonic()
    with pytest.raises(KeyboardInterrupt):
        pdf.load_vision_ocr(source, cache_dir=tmp_path / "cache", languages="en-US", ocr_workers=2)
    assert monotonic() - begin < 5
    assert worker_directories and not any(path.exists() for path in worker_directories)
    assert not list((tmp_path / "cache").rglob("*.failure"))
