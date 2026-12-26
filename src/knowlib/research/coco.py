"""Re-extract two printed COCO metrics from a reviewed, hash-pinned page.

This adapter supports a single AP / AP50 / AP75 / APS / APM / APL table
on the selected page. Page eligibility and row labels require source review.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

from ..artifacts import require
from .loop import validate_source

_HEADER = re.compile(r"\bAP\s+AP50\s+AP75\s+APS\s+APM\s+APL\b", re.IGNORECASE)
_SCORE = re.compile(r"(?<!\S)(\d{1,3}\.\d)(?=\s|$)", re.ASCII)


def _page(data, page):
    try:
        job = subprocess.run(
            ["pdftotext", "-layout", "-f", str(page), "-l", str(page), "-", "-"],
            input=data,
            capture_output=True,
            timeout=30,
            check=True,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError("could not read PDF with pdftotext (Poppler)") from exc
    return job.stdout.decode("utf-8")


def coordinates(text: str, table: int) -> list[tuple[int, int]]:
    """Read ordered values at printed precision. Decline ambiguous layouts."""
    require(re.search(rf"\bTable\s+{table}\b", text, re.IGNORECASE), "missing table number")
    # Superscript 'val' can span lines. Parenthesised gains are annotations.
    normalized = re.sub(r"APval\s*(50|75|S|M|L)\b", r"AP\1", text)
    normalized = re.sub(r"\bAPval\b", "AP", normalized)
    headers = list(_HEADER.finditer(normalized))
    require(len(headers) == 1, "expected exactly one six-column COCO header")
    rows = []
    for line in normalized[headers[0].end() :].splitlines():
        line = re.sub(r"(?<=\d)\s*\(\+\d+\.\d\)", "", line)
        values = _SCORE.findall(line)
        if len(values) < 6:
            continue
        require(len(values) == 6, "ambiguous COCO score columns")
        rows.append((int(values[0].replace(".", "")), int(values[3].replace(".", ""))))
    return rows


def extract(path: Path, source: dict, aid: str) -> dict:
    """Accept an approved label list or separately transcribed scores to check."""
    require(type(source) is dict, "expected a table record")
    if "labels" in source:
        require("rows" not in source and type(source["labels"]) is list, "expected only labels")
        record = {k: v for k, v in source.items() if k != "labels"}
        record["rows"] = [{"label": label, "x": 0, "y": 0} for label in source["labels"]]
    else:
        record = source
    rows = validate_source(record, aid)
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 64 * 1024**2,
        "missing, linked or oversized PDF",
    )
    data = path.read_bytes()
    require(
        data.startswith(b"%PDF-") and hashlib.sha256(data).hexdigest() == record["sha256"],
        "PDF does not match the reviewed hash",
    )
    stamp = re.escape(f"arXiv:{aid}v{record['version']}")
    require(re.search(stamp + r"\b", _page(data, 1)), "unexpected arXiv identifier or version")
    if not rows:
        return record
    pairs = coordinates(_page(data, record["page"]), record["table"])
    require(len(rows) == len(pairs), "table and label counts differ")
    observed = [{"label": r["label"], "x": x, "y": y} for r, (x, y) in zip(rows, pairs, strict=True)]
    require("rows" not in source or rows == observed, "printed scores differ from evidence")
    result = dict(record, rows=observed)
    validate_source(result, aid)
    return result
