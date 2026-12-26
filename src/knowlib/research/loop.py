"""Sequential, budgeted falsification of a two-metric rule.

The reader receives exactly one preselected identifier at a time. Its next
call may depend on the last result. No test source is read before freeze().
"""

from __future__ import annotations

import hashlib
import json
import re
from itertools import combinations
from pathlib import Path

from ..artifacts import encode, expect, locked_directory, require
from .threshold import evaluate, validate_rows
from .threshold_check import check


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def read_json(path: Path):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 2_000_000,
        f"missing, linked or oversized {path.name}",
    )
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def digest(record):
    return hashlib.sha256(encode(record).encode()).hexdigest()


def _fields(value, keys):
    require(type(value) is dict and value.keys() == set(keys.split()), f"expected fields {keys}")


def _positive(value):
    require(type(value) is int and 1 <= value <= 1_000_000, "expected positive integer up to 1000000")


def _text(value):
    require(
        type(value) is str and 0 < len(value) <= 300 and value.strip() == value and value.isprintable(),
        "invalid text",
    )


def validate(plan):
    _fields(plan, "x y budget patience development holdout")
    _text(plan["x"])
    _text(plan["y"])
    require(plan["x"] != plan["y"], "expected distinct metrics")
    _positive(plan["budget"])
    _positive(plan["patience"])
    ids = set()
    for role in ("development", "holdout"):
        queue = plan[role]
        require(type(queue) is list and 1 <= len(queue) <= 100, "expected 1..100 papers per split")
        for paper in queue:
            _fields(paper, "arxiv cost")
            _positive(paper["cost"])
            aid = paper["arxiv"]
            require(
                type(aid) is str
                and re.fullmatch(r"[0-9]{2}(?:0[1-9]|1[0-2])\.[0-9]{4,5}", aid)
                and aid not in ids,
                "invalid or repeated arXiv identifier",
            )
            ids.add(aid)
    reserve = sum(p["cost"] for p in plan["holdout"])
    require(
        reserve + min(p["cost"] for p in plan["development"]) <= plan["budget"],
        "budget must cover the holdout and at least one development paper",
    )
    return reserve


def validate_source(source, aid):
    """An exclusion requires an explicit reason. A missing paper cannot be excluded."""
    base = "arxiv version sha256"
    excluded = isinstance(source, dict) and "exclusion" in source
    _fields(source, base + (" exclusion" if excluded else " page table rows"))
    require(source["arxiv"] == aid, "source identifier does not match request")
    _positive(source["version"])
    sha = source["sha256"]
    require(type(sha) is str and re.fullmatch("[a-f0-9]{64}", sha), "invalid PDF digest")
    if excluded:
        _text(source["exclusion"])
        return []
    _positive(source["page"])
    _positive(source["table"])
    rows = source["rows"]
    # Validate even rows that would later be removed by the overlap filter.
    validate_rows(rows)
    return rows


def _score(rows, margin):
    result = evaluate(rows, margin=margin)
    check(rows, margin, result)
    return result


def _test(rows, margin):
    if len(rows) < 2:
        return {"systems": len(rows), "eligible": 0, "violations": 0, "y_ties": 0, "witness": None}
    result = _score(rows, margin)
    # A test set may falsify the forecast. Never offer a refit on those data.
    return {k: v for k, v in result.items() if k not in ("next_margin", "survivors")}


def _holdout(rows, seen, margin):
    fresh = []
    used = seen.copy()
    for row in rows:
        key = (row["x"], row["y"])
        if key not in used:
            used.add(key)
            fresh.append(row)
    robust = sum(
        (a["x"] - b["x"] >= margin and b["y"] - a["y"] >= 2)
        or (b["x"] - a["x"] >= margin and a["y"] - b["y"] >= 2)
        for a, b in combinations(fresh, 2)
    )
    return {
        "primary": _test(fresh, margin),
        "all_rows": _test(rows, margin),
        "reference": _test(fresh, 1),
        "loss_at_least_two_ticks": robust,
    }


def study(plan, read, *, freeze, develop_only=False, record=lambda step: None):
    """Use one unit grid (one tick = 0.1 points). read(id) returns a source or None."""
    reserve = validate(plan)
    margin, stable, spent = 1, 0, 0
    history, tests, tables = [], [], []
    seen, hashes = set(), set()

    def inspect(paper, role):
        nonlocal spent
        aid = paper["arxiv"]
        data = read(aid)
        if data is None:
            return None, {
                "status": "waiting_for_evidence",
                "role": role,
                "arxiv": aid,
                "cost": paper["cost"],
                "spent": spent,
                "margin": margin,
            }
        rows = validate_source(data, aid)
        require(data["sha256"] not in hashes, "same PDF supplied under multiple identifiers")
        hashes.add(data["sha256"])
        spent += paper["cost"]
        step = {"arxiv": aid, "source_sha256": digest(data), "spent": spent, "margin": margin}
        if not rows:
            step["exclusion"] = data["exclusion"]
        return rows, step

    remaining = list(plan["development"])
    while True:
        if margin > 1000:
            stop = "outside_score_range"
            break
        if stable >= plan["patience"]:
            stop = "patience"
            break
        paper = next((p for p in remaining if spent + p["cost"] + reserve <= plan["budget"]), None)
        if paper is None:
            stop = "budget" if remaining else "exhausted"
            break
        rows, step = inspect(paper, "development")
        if rows is None:
            return step
        remaining.remove(paper)
        if rows:
            tables.append(rows)
            seen.update((r["x"], r["y"]) for r in rows)
            step["result"] = _score(rows, margin)
            margin = step["result"]["next_margin"]
        stable = stable + 1 if margin == step["margin"] else 0
        record(step)
        history.append(step)

    retained = sum(_score(rows, margin)["eligible"] for rows in tables)
    frozen = {
        "plan_sha256": digest(plan),
        "development": history,
        "margin": margin,
        "development_eligible_at_freeze": retained,
        "stop": stop,
        "reserved": reserve,
        "unread_development": [p["arxiv"] for p in remaining],
    }
    freeze(frozen)
    if develop_only:
        return {"status": "frozen", **frozen}
    for paper in plan["holdout"]:
        rows, step = inspect(paper, "holdout")
        if rows is None:
            return step
        step.update(_holdout(rows, seen, margin))
        record(step)
        tests.append(step)
    totals = {
        group: {k: sum(s[group][k] for s in tests) for k in ("eligible", "violations", "y_ties")}
        for group in ("primary", "all_rows", "reference")
    }
    primary = totals["primary"]
    verdict = "refuted" if primary["violations"] else "survived" if primary["eligible"] else "untested"
    return {
        "status": "complete",
        "verdict": verdict,
        "spent": spent,
        "margin": margin,
        "freeze_sha256": digest(frozen),
        "holdout": tests,
        "totals": totals,
        "loss_at_least_two_ticks": sum(s["loss_at_least_two_ticks"] for s in tests),
    }


def run(plan_path: Path, evidence: Path, output: Path, *, verify=False, develop_only=False, resolve=None):
    """Rebuild the decision sequence on every call. Refuse changes to completed steps."""
    plan = read_json(plan_path)
    validate(plan)
    require(not output.is_symlink() and output.resolve() != evidence.resolve(), "use a separate output directory")
    with locked_directory(output, create=not verify):
        marker = output / ".knowlib-research"
        if not marker.exists() and not verify:
            require(not any(output.iterdir()), "a new research directory must be empty")
        expect(marker, "threshold-v1\n", verify)
        expect(output / "plan.json", encode(plan), verify)

        def read(aid):
            path = evidence / f"{aid}.json"
            source = read_json(path) if path.exists() or path.is_symlink() else None
            if resolve is not None:
                source = resolve(aid, source)
            if source is None:
                require(not verify and not (output / f"{aid}.json").exists(), "missing source record")
            return source

        def record(step):
            expect(output / (step["arxiv"] + ".json"), encode(step), verify)

        def freeze(frozen):
            expect(output / "freeze.json", encode(frozen), verify)

        result = study(plan, read, freeze=freeze, record=record, develop_only=develop_only)
        if result["status"] == "complete":
            expect(output / "result.json", encode(result), verify)
        return result
