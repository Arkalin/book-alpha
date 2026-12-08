"""Synthetic physical pages and isolated local OCR verification."""

import platform
import shutil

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


@pytest.mark.skipif(
    platform.system() != "Darwin"
    or not all(shutil.which(tool) for tool in ("swiftc", "pdfinfo", "pdftoppm", "pdftocairo")),
    reason="requires native macOS Vision/Swift and Poppler",
)
def test_real_vision_ocr_on_synthetic_two_page_pdf(tmp_path):
    source = tmp_path / "synthetic.pdf"
    make_pdf(source, [["Synthesized receipt"], ["Artificial inventory"]])
    options = {"cache_dir": tmp_path / "cache", "languages": "en-US"}
    initial = pdf.load_vision_ocr(source, **options)
    assert not initial.failed_pages and initial.cache_hits == 0
    assert "receipt" in initial.pages[0].lower() and "inventory" in initial.pages[1].lower()
    cached = pdf.load_vision_ocr(source, **options)
    assert cached.cache_hits == 2 and cached.pages == initial.pages
