"""Cross-paper budgeting, frozen forecasts, overlap removal and journal replay."""

import copy
import hashlib
import json

import pytest

from knowlib.artifacts import encode
from knowlib.research import loop


def paper(i, cost=1):
    return {"arxiv": f"2101.{i:05d}", "cost": cost}


def source(i, *pairs):
    result = {"arxiv": paper(i)["arxiv"], "version": 1, "sha256": hashlib.sha256(str(i).encode()).hexdigest()}
    if not pairs:
        return dict(result, exclusion="No eligible table")
    return dict(
        result, table=1, page=3, rows=[{"label": str(j), "x": x, "y": y} for j, (x, y) in enumerate(pairs)]
    )


@pytest.fixture
def plan():
    return {
        "x": "accuracy",
        "y": "recall",
        "budget": 5,
        "patience": 2,
        "development": [paper(1), paper(2), paper(3), paper(4)],
        "holdout": [paper(5), paper(6)],
    }


@pytest.fixture
def sources():
    return {
        s["arxiv"]: s
        for s in (
            source(1, (0, 7), (3, 5), (10, 12)),  # 1 -> 4
            source(2, (5, 6), (11, 4), (13, 9)),  # 4 -> 7
            source(3, (20, 1), (21, 2)),
            source(4, (0, 1000), (999, 0)),  # would change rule if inspected
            source(5, (10, 12), (31, 4), (31, 4), (41, 1)),
            source(6, (8, 9), (15, 8)),  # still refutes at 7
        )
    }


def test_blind_split_and_counterexamples(plan, sources):
    events = []
    before = copy.deepcopy((plan, sources))
    result = loop.study(plan, lambda aid: events.append(aid) or sources[aid], freeze=events.append)
    assert events[:3] == [paper(i)["arxiv"] for i in [1, 2, 3]]
    freeze = events[3]
    assert [s["margin"] for s in freeze["development"]] == [1, 4, 7]
    assert freeze["margin"] == 7 and freeze["stop"] == "budget"
    assert freeze["development_eligible_at_freeze"] == 3
    assert freeze["unread_development"] == [paper(4)["arxiv"]]
    assert events[4:] == [paper(5)["arxiv"], paper(6)["arxiv"]]
    assert result["verdict"] == "refuted"
    assert result["spent"] == 5
    assert [s["margin"] for s in result["holdout"]] == [7, 7]
    assert result["totals"]["primary"] == {"eligible": 2, "violations": 2, "y_ties": 0}
    assert result["loss_at_least_two_ticks"] == 1
    assert result["holdout"][0]["primary"]["systems"] == 2
    assert result["holdout"][0]["all_rows"]["systems"] == 4
    assert all("next_margin" not in t["primary"] for t in result["holdout"])
    assert (plan, sources) == before


def test_patience_cost_and_missing(plan, sources):
    plan["patience"] = 1
    plan["development"][1]["cost"] = 30
    sources[paper(3)["arxiv"]] = source(3)
    del sources[paper(4)["arxiv"]]
    result = loop.study(plan, sources.__getitem__, freeze=lambda _: None, develop_only=True)
    assert result["stop"] == "patience"
    assert result["margin"] == 4 and result["development"][-1]["spent"] == 2
    assert result["development"][-1]["exclusion"]
    del sources[paper(5)["arxiv"]]
    pending = loop.study(plan, sources.get, freeze=lambda _: None)
    assert pending == {
        "status": "waiting_for_evidence",
        "role": "holdout",
        "arxiv": paper(5)["arxiv"],
        "spent": 2,
        "margin": 4,
        "cost": 1,
    }


def test_no_coverage_is_not_confirmation(plan, sources):
    sources[paper(1)["arxiv"]] = source(1, (0, 1000), (1000, 0))
    events = []
    result = loop.study(plan, sources.get, freeze=events.append)
    assert events[0]["stop"] == "outside_score_range"
    assert result["margin"] == 1001 and result["verdict"] == "untested"
    assert result["spent"] == 3 and result["totals"]["primary"]["eligible"] == 0


def test_empty_after_overlap(plan, sources):
    plan["development"] = [paper(1)]
    sources[paper(5)["arxiv"]] = source(5, (0, 7), (10, 12))
    sources[paper(6)["arxiv"]] = source(6, (10, 12), (9, 8))
    events = []
    result = loop.study(plan, sources.get, freeze=events.append)
    assert events[0]["stop"] == "exhausted"
    assert result["verdict"] == "untested"
    assert [r["primary"]["systems"] for r in result["holdout"]] == [0, 1]
    assert result["totals"]["all_rows"]["eligible"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"budget": 2},
        {"budget": True},
        {"patience": False},
        {"y": "accuracy"},
        {"holdout": []},
        {"development": [paper(1, True)]},
        {"holdout": [paper(1)]},
        {"x": "\n"},
        {"holdout": [{"arxiv": "../12345", "cost": 1}]},
        {"holdout": [{"arxiv": "2100.12345", "cost": 1}]},
        {"extra": "value"},
        {"development": [paper(1), paper(1)]},
    ],
)
def test_bad_plan_fails_before_access(plan, changes):
    with pytest.raises(ValueError):
        loop.study(dict(plan, **changes), pytest.fail, freeze=pytest.fail)


@pytest.mark.parametrize("mutation", ["wrong-id", "bad-hash", "reuse", "boolean", "extra", "page", "blank"])
def test_bad_table_fails_even_for_filtered_rows(plan, sources, mutation):
    row = sources[paper(5)["arxiv"]]
    if mutation == "boolean":
        row["rows"][0]["x"] = True
    else:
        row.update(
            {
                "wrong-id": {"arxiv": "2401.99999"},
                "bad-hash": {"sha256": "x" * 64},
                "reuse": {"sha256": sources[paper(1)["arxiv"]]["sha256"]},
                "extra": {"other": 1},
                "page": {"page": 0},
                "blank": {"rows": []},
            }[mutation]
        )
    with pytest.raises(ValueError):
        loop.study(plan, sources.get, freeze=lambda _: None)


def test_independent_checker_blocks_writes(monkeypatch, plan, sources):
    evaluate = loop.evaluate
    monkeypatch.setattr(loop, "evaluate", lambda rows, margin: dict(evaluate(rows, margin=margin), eligible=0))
    with pytest.raises(ValueError):
        loop.study(plan, sources.get, freeze=pytest.fail, record=pytest.fail)


def test_duplicate_json_keys(tmp_path):
    p = tmp_path / "input"
    p.write_text('{"outer":{"x":1,"x":1}}')
    with pytest.raises(ValueError, match="duplicate"):
        loop.read_json(p)


def test_freeze_is_a_barrier_and_replay_is_read_only(tmp_path, plan, sources):
    cfg, evidence, out = tmp_path / "spec", tmp_path / "data", tmp_path / "out"
    evidence.mkdir()
    cfg.write_text(json.dumps(plan))
    for aid, source_record in sources.items():
        (evidence / f"{aid}.json").write_text(encode(source_record))
    args = cfg, evidence, out
    paths = []

    def track(aid, record):
        paths.append(aid)
        return record

    assert loop.run(*args, develop_only=True, resolve=track)["status"] == "frozen"
    assert paths == [paper(i)["arxiv"] for i in [1, 2, 3]]
    freeze = out / "freeze.json"
    frozen = freeze.read_text()
    freeze.write_text(frozen.replace('"margin": 7', '"margin": 8'))
    with pytest.raises(ValueError, match="freeze.json"):
        loop.run(*args, resolve=track)
    assert paths == paths[:3] * 2
    freeze.write_text(frozen)
    pending = evidence / (paper(5)["arxiv"] + ".json")
    original = pending.read_text()
    pending.unlink()
    assert loop.run(*args)["status"] == "waiting_for_evidence"
    pending.write_text(original)
    result = loop.run(*args)
    assert result["verdict"] == "refuted"
    before = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    assert loop.run(*args, verify=True) == result
    assert before == {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    pending.write_text(original.replace('"version": 1', '"version": 2'))
    with pytest.raises(ValueError, match="changed"):
        loop.run(*args)
    pending.write_text(original)
    (out / "result.json").write_text("{}")
    with pytest.raises(ValueError, match="result.json"):
        loop.run(*args, verify=True)
    cfg.write_text(encode(dict(plan, patience=1)))
    with pytest.raises(ValueError, match="plan.json"):
        loop.run(*args)


def test_run_never_claims_an_unrelated_folder(tmp_path, plan):
    cfg = tmp_path / "spec"
    cfg.write_text(encode(plan))
    out = tmp_path / "existing"
    out.mkdir()
    (out / "notes.md").touch()
    with pytest.raises(ValueError, match="empty"):
        loop.run(cfg, tmp_path / "data", out)
    assert not (out / ".knowlib-research").exists()
    fresh = tmp_path / "fresh"
    assert loop.run(cfg, tmp_path / "data", fresh)["status"] == "waiting_for_evidence"
    assert (fresh / ".knowlib-research").read_text() == "threshold-v1\n"
