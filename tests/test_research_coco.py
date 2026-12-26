"""COCO extraction guards and offline hypothesis testing."""

import hashlib

import pytest

from knowlib.research import coco, loop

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


def test_extracted_metrics_feed_frozen_test(monkeypatch, tmp_path):
    other = "2102.45678"
    plan = {
        "x": "AP",
        "y": "small-object AP",
        "budget": 2,
        "patience": 1,
        "development": [{"arxiv": AID, "cost": 1}],
        "holdout": [{"arxiv": other, "cost": 1}],
    }

    def page(data, index):
        aid = data.decode().split()[-1]
        if index == 1:
            return f"arXiv:{aid}v1"
        return TABLE if aid == AID else TABLE.replace("43.9", "44.0").replace("20.1", "19.2")

    def read(aid):
        path = tmp_path / f"{aid}.pdf"
        data = f"%PDF-1.6 {aid}".encode()
        path.write_bytes(data)
        source = {
            "arxiv": aid,
            "version": 1,
            "sha256": hashlib.sha256(data).hexdigest(),
            "page": 2,
            "table": 1,
            "labels": ["A", "B"],
        }
        return coco.extract(path, source, aid)

    monkeypatch.setattr(coco, "_page", page)
    freezes = []
    result = loop.study(plan, read, freeze=freezes.append)
    assert freezes[0]["margin"] == 30
    assert result["verdict"] == "refuted"
    assert result["holdout"][0]["primary"]["witness"]["gain"] == 30
