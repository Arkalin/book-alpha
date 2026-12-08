"""Formula-aware PDF conversion and structural Markdown splitting."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from bookalpha.config import ChunkingConfig

PAGE = re.compile(r"^<!--\s*page\s*[:=]?\s*(\d+)\s*-->$", re.I)
TOKEN = re.compile(r"[\u3400-\u9fff]|[a-zA-Z0-9_]+|[^\s]")
HEADING = re.compile(r"^(#{1,6})\s+(.+)")
# Match display math, fences and tables before interpreting their internal lines.
BLOCK = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n[\s\S]*?^(?P=fence)[ \t]*$"
    r"|^[ \t]*\$\$[\s\S]*?\$\$[ \t]*$|^[ \t]*\\\[[\s\S]*?\\\][ \t]*$"
    r"|^[ \t]*\\begin\{(?P<mathenv>align\*?|equation\*?|gather\*?)\}[\s\S]*?"
    r"\\end\{(?P=mathenv)\}[ \t]*$"
    r"|^[ \t]*<table\b[\s\S]*?</table>"
    r"|^(?:[^\n]*\|[^\n]*(?:\n|$))+"
    r"|[^\n]+",
    re.M | re.I,
)


def parse_book_pdf(source_path: str | Path, *, backend: str = "docling") -> str:
    path = Path(source_path)
    if backend == "docling":
        from docling.datamodel.base_models import InputFormat  # type: ignore[import-untyped,import-not-found]
        from docling.datamodel.pipeline_options import PdfPipelineOptions  # type: ignore[import-untyped,import-not-found]
        from docling.document_converter import (  # type: ignore[import-untyped,import-not-found]
            DocumentConverter,
            PdfFormatOption,
        )

        options = PdfPipelineOptions(do_formula_enrichment=True, do_table_structure=True)
        converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )
        doc = converter.convert(path).document
        return "\n\n".join(
            f"<!-- page: {page} -->\n\n{doc.export_to_markdown(page_no=page)}"
            for page in sorted(doc.pages)
        )
    if backend != "mineru":
        raise ValueError(f"Unknown PDF parser: {backend}")
    with TemporaryDirectory() as out:
        subprocess.run(["mineru", "-p", str(path.resolve()), "-o", out], check=True)
        files = list(Path(out).rglob("*_content_list.json"))
        if len(files) != 1:
            raise ValueError("Expected one MinerU content list with page provenance")
        blocks = json.loads(files[0].read_text(encoding="utf-8"))
    lines = []
    last_page = 0
    for block in blocks:
        page = block["page_idx"] + 1
        if page != last_page:
            lines.append(f"<!-- page: {page} -->")
            last_page = page
        kind = block["type"]
        text = block.get("text", "")
        if kind == "table":
            lines.extend(
                [
                    *block.get("table_caption", []),
                    block.get("table_body", ""),
                    *block.get("table_footnote", []),
                ]
            )
        elif kind == "equation":
            lines.append(text if text.strip().startswith("$$") else f"$$\n{text}\n$$")
        elif kind == "text":
            level = int(block.get("text_level", 0))
            lines.append(("#" * min(6, level) + " " if level else "") + text)
        elif kind == "list":
            lines.extend(block.get("list_items", []))
    return "\n\n".join(lines)


def passages(markdown: str, config: ChunkingConfig) -> Iterator[tuple[str, int, str]]:
    limit, overlap = config.target_max_tokens, config.overlap_tokens
    if not 0 <= overlap < limit or not 0 < config.target_min_tokens <= limit:
        raise ValueError("Invalid chunk token limits")
    headings: dict[int, str] = {}
    page = 1
    pieces: list[tuple[int, int, int, int]] = []
    size = 0

    def current() -> tuple[str, int, str]:
        return (
            " / ".join(headings.values()) or "Introduction",
            pieces[0][2],
            markdown[pieces[0][0] : pieces[-1][1]],
        )

    for match in BLOCK.finditer(markdown):
        block = match[0].strip()
        if not block:
            continue
        marker = PAGE.fullmatch(block)
        if marker:
            page = int(marker[1])
            continue
        heading = HEADING.fullmatch(block)
        if heading:
            if pieces:
                yield current()
                pieces, size = [], 0
            depth = len(heading[1])
            headings = {k: v for k, v in headings.items() if k < depth}
            headings[depth] = heading[2]
            continue
        tokens = list(TOKEN.finditer(block))
        atomic = (
            block.startswith(("```", "~~~"))
            or (config.preserve_tables and ("|" in block or block.startswith("<table")))
            or (
                config.preserve_formulas
                and any(m in block for m in ("$", r"\[", r"\(", r"\begin{"))
            )
        )
        # Split long prose into units small enough to carry overlap across adjacent chunks.
        stride = len(tokens) if atomic else min(limit, overlap or limit)
        for i in range(0, len(tokens), stride):
            part = tokens[i : i + stride]
            paragraph_break = pieces and "\n\n" in markdown[pieces[-1][1] : match.start()]
            if pieces and (
                size + len(part) > limit or (size >= config.target_min_tokens and paragraph_break)
            ):
                yield current()
                keep = 0
                for _, _, _, n in reversed(pieces):
                    if keep + n > min(overlap, limit - len(part)):
                        break
                    keep += n
                while pieces and size > keep:
                    size -= pieces.pop(0)[3]
            offset = match.start() + len(match[0]) - len(match[0].lstrip())
            pieces.append((offset + part[0].start(), offset + part[-1].end(), page, len(part)))
            size += len(part)
    if pieces:
        yield current()
