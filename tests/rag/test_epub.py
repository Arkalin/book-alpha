"""Synthetic EPUB 2/3 books and public ingestion/retrieval regression tests."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest
import yaml
from scripts.ingest_books import main

from bookalpha.config import load_rag_config
from bookalpha.rag import providers
from bookalpha.rag.index import IndexLayout, LibraryIndex
from bookalpha.rag.tools import get_chapter_context, search_alpha_ideas, search_remediation
from bookalpha.schemas import LibraryType

pytest.importorskip("lxml")
from bookalpha.rag import epub  # noqa: E402

XHTML_NS = "http://www.w3.org/1999/xhtml"
CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"
NCX_NS = "http://www.daisy.org/z3986/2005/ncx/"


def xhtml(body, *, title="通用标题", doctype=""):
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>{doctype}'
        f'<html xmlns="{XHTML_NS}" xmlns:epub="http://www.idpf.org/2007/ops">'
        f"<head><title>{title}</title></head><body>{body}</body></html>"
    )


def book_members(version):
    ncx = version == "2.0"
    manifest_toc = (
        '<item id="ncx" href="navigation.ncx" media-type="application/x-dtbncx+xml"/>'
        '<item id="toc" href="navigation.xhtml" media-type="application/xhtml+xml"/>'
        if ncx
        else '<item id="toc" href="navigation.xhtml" media-type="application/xhtml+xml" '
        'properties="nav"/>'
    )
    spine_attr = ' toc="ncx"' if ncx else ""
    guide = '<guide><reference type="toc" href="navigation.xhtml"/></guide>' if ncx else ""
    doctype = (
        '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
        '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">'
        if ncx
        else ""
    )
    first_text = f"短期<em>反转</em>{'&nbsp;' if ncx else ' '}信号。"
    extras = (
        ""
        if ncx
        else (
            '<nav epub:type="toc"><ol><li><a href="a.xhtml">内嵌目录副本</a></li></ol></nav>'
            '<script type="application/javascript">DO_NOT_INDEX</script>'
        )
    )
    properties = "" if ncx else ' properties="scripted"'
    return {
        "META-INF/container.xml": (
            f'<container version="1.0" xmlns="{CONTAINER_NS}"><rootfiles>'
            '<rootfile full-path="EPUB/package.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles></container>"
        ),
        "EPUB/package.opf": (
            f'<package xmlns="http://www.idpf.org/2007/opf" version="{version}" '
            'unique-identifier="pub-id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            f"<dc:title>合成量化手册 {version}</dc:title><dc:language>zh</dc:language>"
            f'<dc:identifier id="pub-id">urn:bookalpha:test:{version}</dc:identifier>'
            + ("" if ncx else '<meta property="dcterms:modified">2025-01-01T00:00:00Z</meta>')
            + f"</metadata><manifest>{manifest_toc}"
            '<item id="second" href="Text/a.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="first" href="Text/z%20%E7%AB%A0.xhtml"'
            f' media-type="application/xhtml+xml"{properties}/>'
            '<item id="aux" href="Text/aux.xhtml" media-type="application/xhtml+xml"/>'
            f'</manifest><spine{spine_attr}><itemref idref="toc"/>'
            '<itemref idref="first"/><itemref idref="aux" linear="no"/><itemref idref="second"/>'
            f"</spine>{guide}</package>"
        ),
        "EPUB/navigation.ncx": (
            f'<ncx version="2005-1" xmlns="{NCX_NS}">'
            '<head><meta name="dtb:uid" content="urn:bookalpha:test:2.0"/>'
            '<meta name="dtb:depth" content="1"/><meta name="dtb:totalPageCount" content="0"/>'
            '<meta name="dtb:maxPageNumber" content="0"/></head>'
            "<docTitle><text>合成量化手册 2.0</text></docTitle><navMap>"
            '<navPoint id="n1" playOrder="1"><navLabel><text>第一章</text></navLabel>'
            '<content src="Text/z%20%E7%AB%A0.xhtml#first"/></navPoint>'
            '<navPoint id="n2" playOrder="2"><navLabel><text>成本与换手</text></navLabel>'
            '<content src="Text/a.xhtml"/></navPoint></navMap></ncx>'
        ),
        "EPUB/navigation.xhtml": xhtml(
            ('<div id="toc">' if ncx else '<nav epub:type="toc" id="toc">')
            + '<h1>目录副本</h1><ol><li><a href="Text/z%20%E7%AB%A0.xhtml#first">第一章</a></li>'
            '<li><a href="Text/a.xhtml">成本与换手</a></li>'
            '<li><a href="Text/aux.xhtml">附录</a></li></ol>' + ("</div>" if ncx else "</nav>")
        ),
        # The first chapter follows the second in both ZIP order and filename order.
        "EPUB/Text/a.xhtml": xhtml("<p>成交成本抵消收益。</p>"),
        "EPUB/Text/z 章.xhtml": xhtml(
            f'<h1 id="first">价格压力</h1><p>{first_text}</p>'
            "<p>信号随持有期消退。</p>"
            "<h2>实证观察</h2><p>冲击下降。</p>"
            f"{extras}",
            doctype=doctype,
        ),
        "EPUB/Text/aux.xhtml": xhtml("<p>非线性附录。</p>"),
    }


def write_epub(path, members):
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=ZIP_STORED)
        for name, value in members.items():
            archive.writestr(name, value)


@pytest.fixture
def local_rag(tmp_path, repo_root, monkeypatch):
    cfg = load_rag_config(repo_root / "configs/rag.yaml")
    for lib in LibraryType:
        directory = tmp_path / lib.value
        directory.mkdir()
        setattr(cfg.libraries, f"{lib.value}_raw_dir", str(directory))
        setattr(cfg.libraries, f"{lib.value}_index_dir", str(tmp_path / "indexes" / lib.value))
    config = tmp_path / "rag.yaml"
    config.write_text(yaml.safe_dump({"rag": cfg.model_dump()}))
    monkeypatch.setenv("BOOKALPHA_RAG_CONFIG", str(config))
    monkeypatch.setenv("BOOKALPHA_LLM_CONFIG", str(repo_root / "configs/llm.yaml"))

    def fake_post(endpoint, route, payload, timeout, retries):
        if route == "embeddings":
            return {
                "data": [{"index": i, "embedding": [1, 1]} for i, _ in enumerate(payload["input"])]
            }
        if route == "rerank":
            return {
                "results": [
                    {"index": i, "relevance_score": 1 if payload["query"] in doc else 0}
                    for i, doc in enumerate(payload["documents"])
                ]
            }
        assert route == "chat/completions"
        source = json.loads(payload["messages"][1]["content"])
        tags = dict(
            factor_family="reversal",
            transferability="direct",
            required_fields=["close"],
            unimplementable_fields=[],
            proxy_hints=[],
            decay_symptoms=["COST_EROSION"],
            has_formula=False,
            is_formula_list=False,
            mechanism_summary=source["passage"],
            applicable_regimes=[],
            failure_modes=[],
        )
        return {"choices": [{"message": {"content": json.dumps(tags)}}]}

    monkeypatch.setattr(providers, "_post", fake_post)
    return cfg, config


def test_public_entrypoint_retrieves_epub2_and_epub3_with_exact_provenance(local_rag, monkeypatch):
    pytest.importorskip("faiss")
    pytest.importorskip("rank_bm25")
    pytest.importorskip("jieba")
    cfg, config = local_rag
    ideas = Path(cfg.libraries.alpha_idea_raw_dir)
    fixes = Path(cfg.libraries.remediation_raw_dir)
    (ideas / "中文").mkdir()
    write_epub(ideas / "中文" / "买卖信号.EPUB", book_members("3.0"))
    write_epub(fixes / "成本复盘.epub", book_members("2.0"))
    (ideas / "legacy.md").write_text("<!-- page: 42 -->\n# Existing MD\nMarkdown text.")
    (fixes / "legacy.pdf").touch()

    def fake_pdf(path, *, backend):
        assert path == fixes / "legacy.pdf" and backend == "docling"
        return "<!-- page: 14 -->\n# Existing PDF\nPDF text."

    monkeypatch.setattr("bookalpha.rag.ingest.parse_book_pdf", fake_pdf)
    assert main(["--config", str(config)]) == 0
    layout = IndexLayout(cfg)
    seen_ids = {}
    for lib, version, relative_path, prior_page, prior_book in [
        (LibraryType.ALPHA_IDEA, "3.0", "中文/买卖信号.EPUB", 42, "legacy.md"),
        (LibraryType.REMEDIATION, "2.0", "成本复盘.epub", 14, "legacy.pdf"),
    ]:
        db = LibraryIndex(layout.published()[lib])
        first, subheading, second = [chunk for chunk in db.chunks if chunk.epub_location]
        assert [c.book for c in (first, subheading, second)] == [f"合成量化手册 {version}"] * 3
        assert [c.chapter for c in (first, subheading, second)] == [
            "价格压力",
            "价格压力 / 实证观察",
            "成本与换手",
        ]
        assert first.text == "短期反转 信号。\n\n信号随持有期消退。"
        assert subheading.text == "冲击下降。"
        assert second.text == "成交成本抵消收益。"
        assert all(c.page is None for c in (first, subheading, second))
        assert first.epub_location.model_dump() == {
            "source_path": relative_path,
            "member": "EPUB/Text/z 章.xhtml",
            "section": 1,
            "block": 1,
            "character": 1,
        }
        assert subheading.epub_location.block == 3
        assert second.epub_location.member == "EPUB/Text/a.xhtml"
        context = get_chapter_context(second.chunk_id, window=99)
        assert context.center_chunk == second
        assert not context.previous_chunks and not context.next_chunks
        (legacy,) = [chunk for chunk in db.chunks if chunk.epub_location is None]
        assert legacy.book == prior_book and legacy.page == prior_page
        assert legacy.citation.endswith(f"p. {prior_page}")
        assert get_chapter_context(legacy.chunk_id).center_chunk == legacy
        seen_ids[lib] = [chunk.chunk_id for chunk in db.chunks]

    (idea,) = search_alpha_ideas("短期反转", top_k=1, view="raw_chunk")
    (fix,) = search_remediation(["COST_EROSION"], "成交成本", top_k=1)
    assert idea.chapter == "价格压力" and "短期反转" in idea.text
    assert fix.is_card and fix.text is None and fix.chapter == "成本与换手"
    for hit in (idea, fix):
        source = get_chapter_context(hit.chunk_id).center_chunk
        assert hit.page is None and hit.epub_location == source.epub_location
        assert (
            hit.citation == source.citation
            and "EPUB " in hit.citation
            and "p. " not in hit.citation
        )
    assert main(["--config", str(config)]) == 0
    assert {
        lib: [c.chunk_id for c in LibraryIndex(path).chunks]
        for lib, path in layout.published().items()
    } == seen_ids
    previous = layout.published()
    (fixes / "成本复盘.epub").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Could not parse EPUB .*成本复盘.epub"):
        main(["--config", str(config)])
    assert layout.published() == previous
    assert get_chapter_context(fix.chunk_id).chapter == "成本与换手"


def test_chunk_offsets_disambiguate_repeated_text_and_keep_plain_headings(tmp_path, local_rag):
    from bookalpha.rag.ingest import _epub_chunks

    cfg, _ = local_rag
    cfg.chunking.target_min_tokens = 2
    cfg.chunking.target_max_tokens = 4
    cfg.chunking.overlap_tokens = 0
    path = tmp_path / "same.epub"
    members = book_members("3.0")
    members["EPUB/Text/z 章.xhtml"] = xhtml("<h1>标题</h1><p>甲乙丙丁甲乙丙丁</p><p># 不转义</p>")
    write_epub(path, members)
    chunks = list(_epub_chunks(path, path.name, cfg))
    assert [(c[3].block, c[3].character, c[4]) for c in chunks[:3]] == [
        (1, 1, "甲乙丙丁"),
        (1, 5, "甲乙丙丁"),
        (2, 1, "# 不转义"),
    ]


def encryption(algorithm, member):
    return (
        f'<encryption xmlns="{CONTAINER_NS}" xmlns:enc="http://www.w3.org/2001/04/xmlenc#">'
        f'<enc:EncryptedData><enc:EncryptionMethod Algorithm="{algorithm}"/>'
        f'<enc:CipherData><enc:CipherReference URI="{member}"/></enc:CipherData>'
        "</enc:EncryptedData></encryption>"
    )


def test_obfuscated_fonts_are_not_read(tmp_path):
    path = tmp_path / "font.epub"
    members = book_members("3.0")
    members["META-INF/encryption.xml"] = encryption(
        "http://www.idpf.org/2008/embedding", "EPUB/font.otf"
    )
    members["EPUB/package.opf"] = members["EPUB/package.opf"].replace(
        "</manifest>", '<item id="font" href="font.otf" media-type="font/otf"/></manifest>'
    )
    members["EPUB/font.otf"] = b"unused test bytes"
    write_epub(path, members)
    assert [s.chapter for s in epub.read_epub(path)] == [
        "价格压力",
        "价格压力 / 实证观察",
        "成本与换手",
    ]


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("archive", "File is not a zip file"),
        ("missing", "missing package member 'EPUB/Text/a.xhtml'"),
        ("xml", "invalid XML in 'EPUB/Text/a.xhtml'"),
        ("drm", "DRM-protected EPUBs are not supported"),
        ("images", "no readable body text"),
        ("remote", "expected a local package reference"),
        ("entities", "custom XML entities"),
        ("limit", "exceeds the EPUB XML size limit"),
    ],
)
def test_unsupported_epub_explains_what_failed(tmp_path, monkeypatch, case, message):
    path = tmp_path / "unsupported.epub"
    members = book_members("3.0")
    if case == "archive":
        path.write_bytes(b"not a zip")
    elif case == "missing":
        members.pop("EPUB/Text/a.xhtml")
    elif case == "xml":
        members["EPUB/Text/a.xhtml"] = "<html"
    elif case == "drm":
        members["META-INF/encryption.xml"] = encryption(
            "http://www.w3.org/2001/04/xmlenc#aes128-cbc", "EPUB/Text/a.xhtml"
        )
    elif case == "images":
        for chapter in ("EPUB/Text/a.xhtml", "EPUB/Text/z 章.xhtml"):
            members[chapter] = xhtml('<img src="image.jpg" alt="No body text" />')
    elif case == "remote":
        members["EPUB/package.opf"] = members["EPUB/package.opf"].replace(
            'href="Text/a.xhtml"', 'href="https://example.invalid/external.xhtml"'
        )
    elif case == "entities":
        members["EPUB/Text/a.xhtml"] = xhtml(
            "<p>&example;</p>", doctype='<!DOCTYPE html [<!ENTITY example "replacement">]>'
        )
    elif case == "limit":
        monkeypatch.setattr(epub, "MAX_XML_BYTES", 2048)
        members["EPUB/Text/a.xhtml"] = xhtml("<p>" + "あ" * 1000 + "</p>")
    if case != "archive":
        write_epub(path, members)
    with pytest.raises(ValueError, match=message) as info:
        list(epub.read_epub(path))
    assert str(path) in str(info.value)


def test_epub2_offline_daisy_and_strict_xhtml(tmp_path):
    path = tmp_path / "offline.epub"
    members = book_members("2.0")
    members["EPUB/navigation.ncx"] = (
        '<!DOCTYPE ncx PUBLIC "-//NISO//DTD ncx 2005-1//EN" '
        '"http://www.daisy.org/z3986/2005/ncx-2005-1.dtd">' + members["EPUB/navigation.ncx"]
    )
    members["EPUB/Text/a.xhtml"] = xhtml(
        "<h1>Strict chapter</h1><p>Body from an EPUB 2 section.</p>",
        doctype='<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN" '
        '"http://www.w3.org/TR/xhtml1/DTD/xhtml1-strict.dtd">',
    )
    write_epub(path, members)
    assert any("Strict chapter" in s.chapter for s in epub.read_epub(path))


def test_epub_local_external_dtd_is_not_opened(tmp_path):
    dtd = tmp_path / "sentinel.dtd"
    # An invalid external DTD must not be read; a default local loader would reject it.
    dtd.write_text("<!ENTITY malformed")
    path = tmp_path / "offline.epub"
    members = book_members("2.0")
    members["EPUB/Text/a.xhtml"] = xhtml(
        "<h1>Local DTD is ignored</h1><p>Body.</p>",
        doctype=f'<!DOCTYPE html SYSTEM "{dtd.as_uri()}">',
    )
    write_epub(path, members)
    assert any("Local DTD is ignored" in s.chapter for s in epub.read_epub(path))


@pytest.mark.parametrize(
    "declaration",
    [
        '<!ENTITY custom "unsafe">',
        '<!ENTITY % custom "unsafe">',
        '<!ENTITY custom SYSTEM "{sentinel}">',
        '<!ENTITY % custom SYSTEM "{sentinel}">',
    ],
)
def test_epub_rejects_internal_parameter_and_external_entity_declarations(tmp_path, declaration):
    dtd = tmp_path / "sentinel.dtd"
    dtd.write_text("Must not be read")
    declaration = declaration.format(sentinel=dtd.as_uri())
    members = book_members("2.0")
    members["EPUB/Text/a.xhtml"] = xhtml("<p>Body.</p>", doctype=f"<!DOCTYPE html [{declaration}]>")
    path = tmp_path / "entities.epub"
    write_epub(path, members)
    with pytest.raises(ValueError, match="custom XML entities"):
        list(epub.read_epub(path))
