"""Reproduce the published prediction, with optional PDF extraction and pair export."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from knowlib.artifacts import encode, require
from knowlib.research.coco import extract
from knowlib.research.loop import read_json, study


def verify_design():
    expected = "".join(
        f"{hashlib.sha256((HERE / name).read_bytes()).hexdigest()}  {name}\n"
        for name in ("plan.json", "protocol.md")
    )
    require((HERE / "protocol.sha256").read_text() == expected, "protocol lock mismatch")


def ledger(sources, frozen, result):
    """Independently enumerate directed pairs. Include both sides of the cutoff."""
    seen = {(r["x"], r["y"]) for step in frozen["development"] for r in sources[step["arxiv"]]["rows"]}
    pairs = []
    for step in result["holdout"]:
        aid = step["arxiv"]
        source = sources[aid]
        rows = {}
        for r in source["rows"]:
            key = (r["x"], r["y"])
            if key not in seen:
                rows.setdefault(key, r["label"])
        start = len(pairs)
        for (x1, y1), winner in rows.items():
            for (x0, y0), loser in rows.items():
                if x1 <= x0:
                    continue
                pairs.append(
                    {
                        "arxiv": f"{aid}v{source['version']}",
                        "page": source["page"],
                        "table": source["table"],
                        "winner": winner,
                        "loser": loser,
                        "x_winner": x1,
                        "x_loser": x0,
                        "y_winner": y1,
                        "y_loser": y0,
                        "gain": x1 - x0,
                        "change": y1 - y0,
                        "eligible": int(x1 - x0 >= frozen["margin"]),
                        "reversal": int(y1 < y0),
                    }
                )
        for group, cutoff in (("primary", frozen["margin"]), ("reference", 1)):
            subset = [p for p in pairs[start:] if p["gain"] >= cutoff]
            stats = step[group]
            require(
                len(subset) == stats["eligible"]
                and sum(p["reversal"] for p in subset) == stats["violations"]
                and sum(p["change"] == 0 for p in subset) == stats["y_ties"],
                "ledger disagreement",
            )
    return pairs


def diagnostics(pairs):
    """Descriptive checks specified after inspecting the test data."""
    distinct = {(p["x_winner"], p["y_winner"], p["x_loser"], p["y_loser"]): p for p in pairs}
    return {
        "distinct_pairs": len(distinct),
        "distinct_reversals": sum(p["reversal"] for p in distinct.values()),
        "distinct_eligible": sum(p["eligible"] for p in distinct.values()),
        "reversals_losing_two_ticks_or_more": sum(p["change"] <= -2 for p in pairs),
        "largest_reversed_gain_ticks": max(p["gain"] for p in pairs if p["reversal"]),
        "minimum_eligible_change_ticks": min(p["change"] for p in pairs if p["eligible"]),
        "eligible_without_largest_table": sum(
            p["eligible"] for p in pairs if p["arxiv"].split("v")[0] != "2304.08069"
        ),
    }


def reproduce(pdf_dir=None):
    verify_design()
    plan = read_json(HERE / "plan.json")
    sources = {}
    frozen = {}

    def read(aid):
        record = read_json(HERE / "data" / f"{aid}.json")
        if pdf_dir is not None:
            # Remove the known answers. Recreate both columns from PDF bytes.
            mapping = dict(record)
            mapping["labels"] = [r["label"] for r in mapping.pop("rows")]
            observed = extract(pdf_dir / f"{aid}.pdf", mapping, aid)
            require(observed == record, f"source transcription mismatch for {aid}")
            record = observed
        sources[aid] = record
        return record

    def freeze(record):
        require((HERE / "freeze.json").read_text() == encode(record), "development freeze mismatch")
        frozen.update(record)

    result = study(plan, read, freeze=freeze)
    require((HERE / "result.json").read_text() == encode(result), "holdout report mismatch")
    pairs = ledger(sources, frozen, result)
    return {
        "papers": len(sources),
        "systems_including_repeats": sum(len(s["rows"]) for s in sources.values()),
        "reextracted": pdf_dir is not None,
        "margin_ticks": frozen["margin"],
        "verdict": result["verdict"],
        "totals": result["totals"],
        "exploratory": diagnostics(pairs),
    }, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, help="re-extract both scores from seven pinned <id>.pdf files")
    parser.add_argument("--pairs", type=Path, help="write the primary comparison ledger to a new CSV")
    args = parser.parse_args()
    try:
        summary, pairs = reproduce(args.pdf_dir)
        if args.pairs:
            with args.pairs.open("x", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=pairs[0].keys())
                writer.writeheader()
                writer.writerows(pairs)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(encode(summary), end="")


if __name__ == "__main__":
    main()
