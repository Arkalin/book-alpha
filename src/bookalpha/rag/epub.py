"""Read static EPUB 2/3 text and its package provenance without rendering the book."""

from __future__ import annotations

import io
import os
import posixpath
from collections.abc import Iterator
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as ZlibError

from lxml import etree  # type: ignore[import-not-found,import-untyped]

OCF = "{urn:oasis:names:tc:opendocument:xmlns:container}"
OPF = "{http://www.idpf.org/2007/opf}"
DC = "{http://purl.org/dc/elements/1.1/}"
NCX = "{http://www.daisy.org/z3986/2005/ncx/}"
ENC = "{http://www.w3.org/2001/04/xmlenc#}"
EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"
XHTML = "{http://www.w3.org/1999/xhtml}"
FONT_OBFUSCATION = {"http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"}
FONT_TYPES = {"application/vnd.ms-opentype", "application/font-sfnt", "application/font-woff"}
MAX_ARCHIVE_BYTES = 128 * 1024**2
MAX_ZIP_READ = 8 * 1024**2
MAX_MEMBERS = 10_000
MAX_XML_BYTES = 4 * 1024**2
MAX_TOTAL_XML_BYTES = 32 * 1024**2

HEADINGS = {f"h{i}": i for i in range(1, 7)}
BLOCKS = {
    "address",
    "article",
    "aside",
    "blockquote",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "figure",
    "footer",
    "header",
    "li",
    "main",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "td",
    "th",
    "ul",
}
SKIP = {
    "audio",
    "canvas",
    "head",
    "iframe",
    "img",
    "nav",
    "noscript",
    "object",
    "script",
    "style",
    "svg",
    "template",
    "video",
}


@dataclass(frozen=True)
class EpubSection:
    book: str
    member: str
    chapter: str
    section: int
    first_block: int
    paragraphs: list[str]


class _ZipInput(io.BufferedReader):
    def read(self, size: int | None = -1, /) -> bytes:
        # ZipFile reads the central directory into memory before exposing its entries.
        if size is not None and size > MAX_ZIP_READ:
            raise ValueError("ZIP directory or compressed read exceeds the size limit")
        if size is not None and size >= 0:
            return super().read(size)
        data = super().read(MAX_ZIP_READ + 1)
        if len(data) > MAX_ZIP_READ:
            raise ValueError("ZIP read exceeds the size limit")
        return data


class _NoExternalResources(etree.Resolver):
    def resolve(self, url: str, public_id: str | None, context: object) -> object:
        # Accept legacy XHTML doctypes without ever opening their DTDs.
        return self.resolve_string(b"", context)


def _target(base: str, href: str) -> tuple[str, str]:
    """Resolve a package IRI to a ZIP member and an optional fragment, never to the OS."""
    if any(ord(char) < 32 for char in href):
        raise ValueError(f"invalid package reference {href!r}")
    url = urlsplit(href)
    path = unquote(url.path, errors="strict")
    if not href or url.scheme or url.netloc or url.query or path.startswith("/"):
        raise ValueError(f"expected a local package reference, got {href!r}")
    if "\\" in path or any(ord(char) < 32 for char in path):
        raise ValueError(f"invalid package path {href!r}")
    member = posixpath.normpath(posixpath.join(posixpath.dirname(base), path)) if path else base
    if member in {"", ".", ".."} or member.startswith("../"):
        raise ValueError(f"invalid package path {href!r}")
    return member, unquote(url.fragment, errors="strict")


class _Package:
    def __init__(self, archive: ZipFile) -> None:
        self.archive = archive
        self.remaining = MAX_TOTAL_XML_BYTES
        members = archive.infolist()
        if len(members) > MAX_MEMBERS:
            raise ValueError(f"more than {MAX_MEMBERS} ZIP members")
        if len({info.filename for info in members}) != len(members):
            raise ValueError("duplicate ZIP member names")
        if any(info.flag_bits & 1 for info in members):
            raise ValueError("encrypted ZIP members are not supported")

    def xml(self, member: str) -> etree._Element:
        try:
            info = self.archive.getinfo(member)
        except KeyError as exc:
            raise ValueError(f"missing package member {member!r}") from exc
        limit = min(self.remaining, MAX_XML_BYTES)
        if info.file_size > limit:
            raise ValueError(f"{member!r} exceeds the EPUB XML size limit")
        if info.compress_type not in {ZIP_STORED, ZIP_DEFLATED}:
            raise ValueError(f"unsupported ZIP compression in {member!r}")
        with self.archive.open(info) as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"{member!r} exceeds the EPUB XML size limit")
        self.remaining -= len(data)
        parser = etree.XMLParser(
            no_network=True,
            load_dtd=False,
            resolve_entities=False,
            decompress=False,
            remove_comments=True,
            remove_pis=True,
            collect_ids=False,
        )
        parser.resolvers.add(_NoExternalResources())
        try:
            root = etree.fromstring(data, parser)
        except etree.XMLSyntaxError as exc:
            raise ValueError(f"invalid XML in {member!r}: {exc}") from exc
        dtd = root.getroottree().docinfo.internalDTD
        if dtd is not None and dtd.entities():
            raise ValueError(f"custom XML entities in {member!r} are not supported")
        return root

    def check_encryption(self, opf_path: str, manifest: dict[str, etree._Element]) -> None:
        if "META-INF/encryption.xml" not in self.archive.NameToInfo:
            return
        enc = self.xml("META-INF/encryption.xml")
        entries = enc.findall(f"{ENC}EncryptedData")
        if not entries or len(entries) != len(enc):
            raise ValueError("encrypted or DRM-protected EPUBs are not supported")
        # Font obfuscation is not content encryption. Ignore these fonts without reading them.
        fonts = set()
        for item in manifest.values():
            media = item.get("media-type", "")
            if media.startswith("font/") or media in FONT_TYPES:
                fonts.add(_target(opf_path, item.get("href", ""))[0])
        for entry in entries:
            algorithm = entry.find(f"{ENC}EncryptionMethod")
            resource = entry.find(f"{ENC}CipherData/{ENC}CipherReference")
            if (
                algorithm is None
                or algorithm.get("Algorithm") not in FONT_OBFUSCATION
                or resource is None
                or _target("", resource.get("URI", ""))[0] not in fonts
            ):
                raise ValueError("encrypted or DRM-protected EPUBs are not supported")


def _tag(node: etree._Element) -> str:
    if not isinstance(node.tag, str):
        return ""
    return str(node.tag.rsplit("}", 1)[-1])


def _toc(node: etree._Element) -> bool:
    return "toc" in node.get(EPUB_TYPE, "").split() or "doc-toc" in node.get("role", "").split()


def _plain(node: etree._Element) -> str:
    return " ".join("".join(node.itertext()).split())


def _navigation_labels(
    package: _Package, opf: str, nav: etree._Element | None, ncx: etree._Element | None
) -> dict[str, str]:
    pairs: list[tuple[str, str]] = []
    if nav is not None:
        path, _ = _target(opf, nav.get("href", ""))
        tree = package.xml(path)
        for menu in tree.iter(f"{XHTML}nav"):
            if _toc(menu):
                pairs.extend(
                    (link.get("href", ""), _plain(link)) for link in menu.iter(f"{XHTML}a")
                )
    elif ncx is not None:
        path, _ = _target(opf, ncx.get("href", ""))
        tree = package.xml(path)
        for point in tree.iter(f"{NCX}navPoint"):
            content = point.find(f"{NCX}content")
            label = point.find(f"{NCX}navLabel/{NCX}text")
            if content is not None and label is not None:
                pairs.append((content.get("src", ""), _plain(label)))
    else:
        return {}
    labels: dict[str, str] = {}
    for href, label_text in pairs:
        if label_text:
            try:
                member, _ = _target(path, href)
            except ValueError:
                continue  # Links are metadata only; don't follow external targets.
            labels.setdefault(member, label_text)
    return labels


def _body_blocks(body: etree._Element, toc_ids: set[str]) -> Iterator[tuple[int, str]]:
    pending: list[str] = []

    def flush(level: int) -> Iterator[tuple[int, str]]:
        text = " ".join("".join(pending).split())
        pending.clear()
        if text:
            yield level, text

    def walk(node: etree._Element) -> Iterator[tuple[int, str]]:
        if isinstance(node, etree._Entity):
            # XHTML 1.1 can refer to names from its external DTD. Use only built-in names.
            pending.append(unescape(node.text or ""))
            return
        tag = _tag(node)
        if (
            tag in SKIP
            or _toc(node)
            or node.get("id") in toc_ids
            or node.get("hidden") is not None
            or node.get("aria-hidden") == "true"
        ):
            return
        if tag == "br":
            pending.append(" ")
            return
        level = HEADINGS.get(tag, 0)
        boundary = tag in BLOCKS or level > 0
        if boundary:
            yield from flush(0)
        if node.text:
            pending.append(node.text)
        for child in node:
            yield from walk(child)
            if child.tail:
                pending.append(child.tail)
        if boundary:
            yield from flush(level)

    yield from walk(body)
    yield from flush(0)


def _chapter_sections(
    book: str, member: str, fallback: str, body: etree._Element, toc_ids: set[str]
) -> Iterator[EpubSection]:
    headings: dict[int, str] = {}
    paragraphs: list[str] = []
    section, first_block = 1, 1
    for level, text in _body_blocks(body, toc_ids):
        if not level:
            paragraphs.append(text)
            continue
        if paragraphs:
            name = " / ".join(headings.values()) or fallback
            yield EpubSection(book, member, name, section, first_block, paragraphs)
            first_block += len(paragraphs)
            section += 1
            paragraphs = []
        headings = {old: title for old, title in headings.items() if old < level}
        headings[level] = text
    if paragraphs:
        name = " / ".join(headings.values()) or fallback
        yield EpubSection(book, member, name, section, first_block, paragraphs)


def _sections(package: _Package, default_title: str) -> Iterator[EpubSection]:
    container = package.xml("META-INF/container.xml")
    rootfile = container.find(f"{OCF}rootfiles/{OCF}rootfile")
    if rootfile is None or rootfile.get("media-type") != "application/oebps-package+xml":
        raise ValueError("container.xml has no EPUB package rootfile")
    opf, _ = _target("", rootfile.get("full-path", ""))
    tree = package.xml(opf)
    if tree.tag != f"{OPF}package" or tree.get("version", "").split(".", 1)[0] not in {"2", "3"}:
        raise ValueError("expected an EPUB 2 or EPUB 3 package")
    title = tree.find(f"{OPF}metadata/{DC}title")
    book = (_plain(title) if title is not None else "") or default_title
    manifest = {}
    nav = None
    for item in tree.findall(f"{OPF}manifest/{OPF}item"):
        item_id = item.get("id")
        if not item_id or item_id in manifest:
            raise ValueError("missing or duplicate manifest ID")
        manifest[item_id] = item
        if "nav" in item.get("properties", "").split():
            nav = item
    spine = tree.find(f"{OPF}spine")
    if spine is None or not len(spine):
        raise ValueError("package has no reading spine")
    package.check_encryption(opf, manifest)
    labels = _navigation_labels(package, opf, nav, manifest.get(spine.get("toc")))
    guide_tocs: dict[str, set[str]] = {}
    for ref in tree.findall(f"{OPF}guide/{OPF}reference"):
        if ref.get("type") == "toc":
            member, anchor = _target(opf, ref.get("href", ""))
            guide_tocs.setdefault(member, set()).add(anchor)

    seen = set()
    for ref in spine.findall(f"{OPF}itemref"):
        item = manifest.get(ref.get("idref"))
        if item is None:
            raise ValueError(f"spine references missing manifest ID {ref.get('idref')!r}")
        if (
            ref.get("linear") == "no"
            or "nav" in item.get("properties", "").split()
            or item.get("media-type") != "application/xhtml+xml"
        ):
            continue
        member, _ = _target(opf, item.get("href", ""))
        toc_ids = guide_tocs.get(member, set())
        if member in seen or "" in toc_ids:
            continue
        seen.add(member)
        html = package.xml(member)
        if html.tag not in {"html", f"{XHTML}html"}:
            raise ValueError(f"expected an XHTML chapter in {member!r}")
        ns = XHTML if html.tag.startswith(XHTML) else ""
        body = html.find(f"{ns}body")
        if body is None:
            raise ValueError(f"missing XHTML body in {member!r}")
        html_title = html.find(f"{ns}head/{ns}title")
        fallback = labels.get(member) or (_plain(html_title) if html_title is not None else "")
        yield from _chapter_sections(book, member, fallback or member, body, toc_ids)


def read_epub(path: Path) -> Iterator[EpubSection]:
    try:
        with _ZipInput(io.FileIO(path, "rb")) as stream:
            if os.fstat(stream.fileno()).st_size > MAX_ARCHIVE_BYTES:
                raise ValueError("archive exceeds the 128 MiB size limit")
            with ZipFile(stream) as archive:
                sections = _sections(_Package(archive), path.stem)
                first = next(sections, None)
                if first is None:
                    raise ValueError(
                        "no readable body text in the primary XHTML spine "
                        "(image-only or unsupported content)"
                    )
                yield first
                yield from sections
    except (
        BadZipFile,
        EOFError,
        OSError,
        ValueError,
        RuntimeError,
        NotImplementedError,
        ZlibError,
    ) as exc:
        raise ValueError(f"Could not parse EPUB {path}: {exc}") from exc
