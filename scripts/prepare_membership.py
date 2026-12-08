"""Reconstruct CSI300/CSI500 membership from the official changes for 2016–2025.

The joshuaxql archive supplies the 2015-12-31 anchor, trading calendar and
independent month-end checks. The reviewed notice catalog supplies effective
dates, original attachments and content hashes. Requires openpyxl, xlrd, pypdf.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

INDEX_CODES = {"csi300": "000300", "csi500": "000905"}
CATALOG = Path(__file__).with_name("csi_notices.csv")


def _provider_code(code: str) -> str:
    if not re.fullmatch(r"[036]\d{5}", code):
        raise ValueError(f"Unexpected A-share code {code!r}")
    # The vendor stores this issuer's entire price history under its new identifier.
    return "302132" if code == "300114" else code


def _write_atomic(path: Path, content: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
        temp = Path(staged.name)
    try:
        temp.write_bytes(content)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _attachment(row: dict[str, str], cache: Path) -> tuple[str, bytes]:
    url = row["attachment_url"]
    suffix = Path(url).suffix
    path = cache / (row["sha256"] + suffix)
    if path.is_file():
        blob = path.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            blob = response.read()
    if hashlib.sha256(blob).hexdigest() != row["sha256"]:
        raise ValueError(f"Attachment hash mismatch for CSI notice {row['notice_id']}")
    if not path.exists():
        _write_atomic(path, blob)
    return suffix, blob


def _pdf_changes(blob: bytes) -> dict[tuple[str, str], set[str]]:
    from pypdf import PdfReader

    changes: dict[tuple[str, str], set[str]] = defaultdict(set)
    active = None
    sections = {"沪深300指数样本调整名单": "csi300", "中证500指数样本调整名单": "csi500"}
    for page in PdfReader(BytesIO(blob)).pages:
        for line in page.extract_text().splitlines():
            compact = line.replace(" ", "")
            if "指数" in compact and "名单" in compact:
                active = sections.get(compact.rstrip("：:"))
            if active and re.match(r"^\s*\d{6}", line):
                codes = re.findall(r"(?<!\d)\d{6}(?!\d)", line)
                if len(codes) != 2:
                    raise ValueError(f"Unexpected pair of codes in CSI notice row {line!r}")
                for direction, code in zip(("out", "in"), codes, strict=True):
                    changes[active, direction].add(_provider_code(code))
    return changes


def _excel_changes(blob: bytes) -> dict[tuple[str, str], set[str]]:
    changes: dict[tuple[str, str], set[str]] = defaultdict(set)
    with pd.ExcelFile(BytesIO(blob)) as book:
        if {"调入", "调出"} <= set(book.sheet_names):
            for sheet, direction in (("调入", "in"), ("调出", "out")):
                data = book.parse(sheet, dtype=str)
                for group, code in INDEX_CODES.items():
                    for value in data[data.iloc[:, 0] == code].iloc[:, 2]:
                        changes[group, direction].add(_provider_code(value))
        else:
            # A few merger notices identify the newly listed issuer only by name.
            new_listings = {"中国外运": "601598", "中国能建": "601868"}
            data = book.parse(0, header=None, dtype=str)
            for group, code in INDEX_CODES.items():
                for row in data[data.iloc[:, 0] == code].itertuples(index=False, name=None):
                    outgoing = _provider_code(row[2])
                    incoming = _provider_code(new_listings.get(row[5], row[4]))
                    changes[group, "out"].add(outgoing)
                    changes[group, "in"].add(incoming)
    return changes


def reconstruct(archive: Path, cache: Path, end_year: int) -> pd.DataFrame:
    """Replay the published changes, preserving the archive's stable instrument keys."""
    anchor = "2015-12-31"
    if not 2016 <= end_year <= 2025:
        raise ValueError("The reviewed notice catalog covers 2016–2025")
    with ZipFile(archive) as source:
        days = source.read("cn_data/calendars/day.txt").decode().splitlines()
        days = [day for day in days if anchor <= day <= f"{end_year}-12-31"]
        if (
            not days
            or days[0] != anchor
            or days[-1][:7] != f"{end_year}-12"
            or int(days[-1][-2:]) < 28
            or days != sorted(set(days))
        ):
            raise ValueError("Archive calendar does not cover the requested period")
        snapshots = {}
        for group in INDEX_CODES:
            with source.open(f"cn_data/instruments/{group}.txt") as stream:
                frame = pd.read_csv(stream, sep="\t", names=["code", "start", "end"], dtype=str)
                frame["code"] = frame.code.str[:6].map(_provider_code)
                snapshots[group] = frame

    def members_on(group: str, day: str) -> set[str]:
        spans = snapshots[group]
        return set(spans.loc[(spans.start <= day) & (spans.end >= day), "code"])

    cache.mkdir(parents=True, exist_ok=True)
    with CATALOG.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["effective_date"] <= days[-1]]
    events = {}
    for row in rows:
        day = row["effective_date"]
        if day not in days or day in events or day < row["publication_date"]:
            raise ValueError(f"Invalid effective date for notice {row['notice_id']}")
        suffix, blob = _attachment(row, cache)
        events[day] = _pdf_changes(blob) if suffix == ".pdf" else _excel_changes(blob)
        if not any(events[day].values()):
            raise ValueError(f"No membership changes found for {day}")

    starts = {group: dict.fromkeys(members_on(group, anchor), days[1]) for group in INDEX_CODES}
    spans = []
    for pos, day in enumerate(days[1:], start=1):
        month_end = pos == len(days) - 1 or day[:7] != days[pos + 1][:7]
        changes = events.get(day, {})
        for group, active in starts.items():
            removals = changes.get((group, "out"), set())
            additions = changes.get((group, "in"), set())
            if (
                len(additions) != len(removals)
                or (additions & active.keys())
                or removals - active.keys()
            ):
                raise ValueError(f"Inconsistent membership change for {group} on {day}")
            for code in removals:
                spans.append((group, code, active.pop(code), days[pos - 1]))
            active.update(dict.fromkeys(additions, day))
            if len(active) != int(group[3:]):
                raise ValueError(f"Unexpected member count for {group} on {day}")
            if month_end and set(active) != members_on(group, day):
                raise ValueError(f"Official changes disagree with the {day} {group} snapshot")
    for group, active in starts.items():
        spans.extend((group, code, start, days[-1]) for code, start in active.items())
    data = pd.DataFrame(spans, columns=["universe", "instrument", "start_date", "end_date"])
    data["instrument"] = data.instrument.map(lambda c: ("SH" if c.startswith("6") else "SZ") + c)
    return data.sort_values(["universe", "instrument", "start_date"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="joshuaxql cn_data.zip")
    parser.add_argument("--output", required=True, type=Path, help="Membership interval CSV")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/csi_notices"))
    parser.add_argument("--end-year", type=int, choices=range(2016, 2026), default=2025)
    args = parser.parse_args()
    table = reconstruct(args.archive, args.cache_dir, args.end_year)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(args.output, table.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    print(f"Saved {len(table)} verified membership intervals to {args.output}")


if __name__ == "__main__":
    main()
