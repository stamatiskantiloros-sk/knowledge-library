"""COCO extraction guards and the offline seven-paper reproduction."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from knowlib.research import coco

TABLE = """Table 1. Models
Model Epoch AP AP50 AP75 APS APM APL
Alpha 12 41.0 60.5 42.3 20.1 43.5 52.5
Missing 12 45.0 61.0 - - - -
Beta 12 43.9(+2.9) 62.4 43.8 9.5(+3.2) 45.8 61.1
"""
AID = "2101.12345"


def test_superscripts_and_deltas():
    split = TABLE.replace("AP AP50 AP75 APS APM APL", "APval APval\n 50 APval\n 75 APval\n S APval\n M APval\n L")
    assert coco.coordinates(TABLE, 1) == coco.coordinates(split, 1) == [(410, 201), (439, 95)]


@pytest.mark.parametrize(
    "bad",
    [
        TABLE * 2,
        TABLE.replace("APS", "APM"),
        TABLE.replace("Table 1", "Table 10"),
        TABLE.replace("Alpha", "Alpha 12.0"),
    ],
)
def test_ambiguous_page_rejected(bad):
    with pytest.raises(ValueError):
        coco.coordinates(bad, 1)


def test_pinned_pdf_round_trip(monkeypatch, tmp_path):
    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(b"%PDF-1.6\nTest")
    mapping = {
        "arxiv": AID,
        "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "version": 1,
        "page": 5,
        "table": 1,
        "labels": ["Alpha", "Beta"],
    }

    def page(data, index):
        assert data == pdf.read_bytes()
        return {1: "arXiv:2101.12345v1 [cs.CV]", 5: TABLE}[index]

    monkeypatch.setattr(coco, "_page", page)
    result = coco.extract(pdf, mapping, AID)
    assert result["rows"] == [{"label": "Alpha", "x": 410, "y": 201}, {"label": "Beta", "x": 439, "y": 95}]
    assert coco.extract(pdf, result, AID) == result
    for changes in ({"version": 2}, {"labels": ["A", "B", "C"]}, {"labels": ["A", "A"]}):
        with pytest.raises(ValueError):
            coco.extract(pdf, dict(mapping, **changes), AID)
    result["rows"][0]["y"] += 1
    with pytest.raises(ValueError, match="printed scores"):
        coco.extract(pdf, result, AID)
    monkeypatch.setattr(coco, "_page", pytest.fail)
    pdf.write_bytes(pdf.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="hash"):
        coco.extract(pdf, mapping, AID)


def test_public_reproduction_runs_without_packages(tmp_path):
    runner = Path(__file__).resolve().parents[1] / "experiments" / "coco-transfer" / "run.py"
    csv_path = tmp_path / "ledger.csv"
    command = [sys.executable, "-I", "-S", str(runner), "--pairs", str(csv_path)]
    report = json.loads(subprocess.check_output(command, cwd=tmp_path))
    assert report["margin_ticks"] == 48 and report["verdict"] == "survived"
    assert report["systems_including_repeats"] == 124 and report["papers"] == 7
    assert report["totals"]["all_rows"]["eligible"] == 158
    assert report["exploratory"]["distinct_pairs"] == 372
    with csv_path.open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 400
    assert sum(int(p["change"]) < 0 for p in pairs) == 33
    eligible = [r for r in pairs if int(r["gain"]) >= 48]
    assert len(eligible) == 97 and min(int(p["change"]) for p in eligible) == 22
    assert subprocess.run(command, cwd=tmp_path, capture_output=True, check=False).returncode != 0
