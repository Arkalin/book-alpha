import hashlib
from zipfile import ZipFile

import pandas as pd
import pytest
from scripts import prepare_membership


def test_effective_day_precedes_month_end_snapshot(tmp_path, monkeypatch):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as data:
        days = ["2015-12-31", "2016-01-04", "2016-06-10", "2016-06-13", "2016-06-30", "2016-12-30"]
        data.writestr("cn_data/calendars/day.txt", "\n".join(days))
        for group, count, prefix in [("csi300", 300, "6"), ("csi500", 500, "0")]:
            records = []
            for i in range(1, count + 1):
                code = f"{prefix}{i:05d}"
                end = "2016-06-29" if code == "600001" else days[-1]
                records.append(f"{code}.{'SH' if prefix == '6' else 'SZ'}\t{days[0]}\t{end}")
            if group == "csi300":
                records.append("600890.SH\t2016-06-30\t2016-12-30")
            data.writestr(f"cn_data/instruments/{group}.txt", "\n".join(records))
    notice = tmp_path / "notices.csv"
    pd.DataFrame(
        [
            {
                "effective_date": "2016-06-13",
                "publication_date": "2016-06-01",
                "notice_id": "fixture",
            }
        ]
    ).to_csv(notice, index=False)
    monkeypatch.setattr(prepare_membership, "CATALOG", notice)
    monkeypatch.setattr(prepare_membership, "_attachment", lambda row, cache: (".xlsx", b""))
    changes = {("csi300", "out"): {"600001"}, ("csi300", "in"): {"600890"}}
    monkeypatch.setattr(prepare_membership, "_excel_changes", lambda blob: changes)
    intervals = prepare_membership.reconstruct(archive, tmp_path, 2016).set_index("instrument")
    assert intervals.loc["SH600001", "end_date"] == "2016-06-10"
    assert intervals.loc["SH600890", "start_date"] == "2016-06-13"
    changes["csi300", "in"] = {"600888"}
    with pytest.raises(ValueError, match="snapshot"):
        prepare_membership.reconstruct(archive, tmp_path, 2016)


def test_notice_hash_and_stable_provider_code(tmp_path):
    digest = hashlib.sha256(b"expected receipt").hexdigest()
    (tmp_path / f"{digest}.pdf").write_bytes(b"partial receipt")
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare_membership._attachment(
            {
                "attachment_url": "https://example.org/change.pdf",
                "sha256": digest,
                "notice_id": "1",
            },
            tmp_path,
        )
    assert prepare_membership._provider_code("300114") == "302132"
