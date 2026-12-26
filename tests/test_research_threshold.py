"""Exhaustive, differential, boundary, and validation tests for threshold evaluator."""

from __future__ import annotations

import copy
import json
from itertools import combinations, permutations, product
from random import Random

import pytest

from knowlib.research.threshold import evaluate


def _oracle(rows: list[dict], *, margin: int) -> dict:
    """Direct O(n^2) reference implementation over unordered pairs."""
    eligible = 0
    violations = 0
    y_ties = 0
    offenders: list[tuple[int, int, str, str]] = []

    for a, b in combinations(rows, 2):
        if a["x"] == b["x"]:
            continue
        winner, loser = (a, b) if a["x"] > b["x"] else (b, a)
        gain = winner["x"] - loser["x"]
        if gain < margin:
            continue
        eligible += 1
        if winner["y"] < loser["y"]:
            violations += 1
            offenders.append((-gain, -(loser["y"] - winner["y"]), winner["label"], loser["label"]))
        elif winner["y"] == loser["y"]:
            y_ties += 1

    if offenders:
        neg_gain, neg_loss, w_label, l_label = min(offenders)
        witness = {"winner": w_label, "loser": l_label, "gain": -neg_gain, "loss": -neg_loss}
        next_margin = max(margin, -neg_gain + 1)
    else:
        witness = None
        next_margin = margin

    survivors = sum(1 for a, b in combinations(rows, 2) if abs(a["x"] - b["x"]) >= next_margin)
    return {
        "systems": len(rows),
        "eligible": eligible,
        "violations": violations,
        "y_ties": y_ties,
        "witness": witness,
        "next_margin": next_margin,
        "survivors": survivors,
    }


def _row(label: str, x: int, y: int) -> dict:
    return {"label": label, "x": x, "y": y}


def test_exhaustive_three_system_grid():
    points = list(product((0, 1, 2), (0, 1, 2)))
    for p0, p1, p2 in product(points, repeat=3):
        rows = [_row("S0", *p0), _row("S1", *p1), _row("S2", *p2)]
        for margin in (1, 2, 3):
            got = evaluate(rows, margin=margin)
            assert got == _oracle(rows, margin=margin)
            assert json.loads(json.dumps(got)) == got
            follow_up = evaluate(rows, margin=got["next_margin"])
            assert follow_up["eligible"] == got["survivors"]
            assert follow_up["violations"] == 0
            assert follow_up["witness"] is None
            assert follow_up["next_margin"] == got["next_margin"]
            assert follow_up["survivors"] == got["survivors"]


@pytest.mark.parametrize("seed", range(12))
def test_seeded_differential_checks(seed: int):
    rng = Random(seed)
    n = rng.choice([2, 3, 5, 12, 35, 80])
    # Mix full-range and tight tie-heavy grids.
    if seed % 3 == 0:
        xs = [rng.choice([0, 10, 20, 50, 50, 1000]) for _ in range(n)]
        ys = [rng.choice([0, 50, 50, 500, 1000]) for _ in range(n)]
    else:
        xs = [rng.randint(0, 1000) for _ in range(n)]
        ys = [rng.randint(0, 1000) for _ in range(n)]
    rows = [_row(f"sys-{i:03d}", x, y) for i, (x, y) in enumerate(zip(xs, ys, strict=True))]
    for margin in (1, 2, 10, 50, 250, 1000, 1001):
        got = evaluate(rows, margin=margin)
        assert got == _oracle(rows, margin=margin)


def test_max_supported_size_500():
    rng = Random(2026)
    rows = [_row(f"m-{i:03d}", rng.randint(0, 1000), rng.randint(0, 1000)) for i in range(500)]
    got = evaluate(rows, margin=200)
    assert got == _oracle(rows, margin=200)
    follow = evaluate(rows, margin=got["next_margin"])
    assert follow["violations"] == 0
    assert follow["eligible"] == got["survivors"]


def test_x_ties_ignored_and_y_ties_counted_only_among_eligible():
    rows = [
        _row("A", 100, 900),  # x-tie with B (ignored despite huge y drop)
        _row("B", 100, 100),
        _row("C", 109, 100),  # gain 9 over A/B (< margin 10), y-tie with B ignored
        _row("D", 110, 100),  # gain 10 over A (violation) and B (eligible y-tie)
        _row("E", 120, 900),  # gain 20 over A (eligible y-tie) and B, gain 11 over C, gain 10 over D
    ]
    got = evaluate(rows, margin=10)
    assert got == {
        "systems": 5,
        "eligible": 6,  # (D,A), (D,B), (E,A), (E,B), (E,C), (E,D)
        "violations": 1,  # (D,A) gain=10, loss=800
        "y_ties": 2,  # (D,B) and (E,A)
        "witness": {"winner": "D", "loser": "A", "gain": 10, "loss": 800},
        "next_margin": 11,
        "survivors": 3,  # (E,A) gain=20, (E,B) gain=20, (E,C) gain=11
    }


def test_witness_tie_breaking_priority():
    # 1. Higher gain beats much larger loss at smaller gain.
    rows_gain = [
        _row("L1", 100, 500),
        _row("W1", 149, 0),  # (W1, L1): gain 49, loss 500
        _row("W2", 150, 499),  # (W2, L1): gain 50, loss 1; (W2, W1): clean
    ]
    assert evaluate(rows_gain, margin=10)["witness"] == {
        "winner": "W2",
        "loser": "L1",
        "gain": 50,
        "loss": 1,
    }

    # 2. Equal max gain: larger loss wins.
    rows_loss = [
        _row("A", 100, 500),
        _row("B", 100, 520),
        _row("C", 150, 490),  # vs A: gain 50, loss 10; vs B: gain 50, loss 30
    ]
    assert evaluate(rows_loss, margin=50)["witness"] == {
        "winner": "C",
        "loser": "B",
        "gain": 50,
        "loss": 30,
    }

    # 3. Equal max gain and max loss: lexicographically earliest winner wins,
    #    even if another winner has a lexicographically earlier loser.
    rows_winner = [
        _row("A_loser", 100, 500),
        _row("Z_loser", 100, 500),
        _row("Alpha", 150, 400),  # (Alpha, A_loser) beats (Beta, A_loser)
        _row("Beta", 150, 400),
    ]
    assert evaluate(rows_winner, margin=50)["witness"] == {
        "winner": "Alpha",
        "loser": "A_loser",
        "gain": 50,
        "loss": 100,
    }

    rows_winner_vs_loser = [
        _row("Z_loser", 100, 100),
        _row("A_loser", 110, 200),
        _row("Alpha", 150, 0),  # (Alpha, Z_loser): gain 50, loss 100
        _row("Beta", 160, 100),  # (Beta, A_loser): gain 50, loss 100; (Beta, Z_loser): y-tie
    ]
    assert evaluate(rows_winner_vs_loser, margin=1)["witness"] == {
        "winner": "Alpha",
        "loser": "Z_loser",
        "gain": 50,
        "loss": 100,
    }

    # 4. Equal gain, loss, and winner: lexicographically earliest loser wins.
    rows_loser = [
        _row("LoserB", 100, 500),
        _row("LoserA", 100, 500),
        _row("Win", 160, 400),
    ]
    assert evaluate(rows_loser, margin=60)["witness"] == {
        "winner": "Win",
        "loser": "LoserA",
        "gain": 60,
        "loss": 100,
    }


def test_threshold_boundary_and_no_fitting_when_clean():
    rows = [
        _row("Lo", 100, 500),
        _row("Mid", 109, 400),  # gain 9 over Lo (violation at margin <= 9)
        _row("Hi", 110, 600),  # gain 10 over Lo (clean), gain 1 over Mid (clean)
        _row("Top", 111, 700),  # gain 11 over Lo (clean), gain 2 over Mid, gain 1 over Hi
    ]
    # At margin=10: Mid-Lo (gain 9) is ineligible, all eligible pairs are clean.
    # Must NOT fit/lower next_margin below input margin.
    clean = evaluate(rows, margin=10)
    assert clean == {
        "systems": 4,
        "eligible": 2,  # (Hi, Lo) gain=10, (Top, Lo) gain=11
        "violations": 0,
        "y_ties": 0,
        "witness": None,
        "next_margin": 10,
        "survivors": 2,
    }

    # At margin=9: Mid-Lo becomes eligible and violates -> next_margin jumps to 10.
    viol = evaluate(rows, margin=9)
    assert viol == {
        "systems": 4,
        "eligible": 3,
        "violations": 1,
        "y_ties": 0,
        "witness": {"winner": "Mid", "loser": "Lo", "gain": 9, "loss": 100},
        "next_margin": 10,
        "survivors": 2,
    }

    # Even with all clean pairs at margin=1, passing margin=500 must not lower next_margin.
    strictly_monotone = [_row("A", 0, 0), _row("B", 500, 500), _row("C", 1000, 1000)]
    res = evaluate(strictly_monotone, margin=500)
    assert res["violations"] == 0
    assert res["next_margin"] == 500
    assert res["survivors"] == 3


def test_max_gain_1000_violation_pushes_next_margin_to_1001():
    rows = [_row("LowX", 0, 1000), _row("HighX", 1000, 0)]
    res = evaluate(rows, margin=1)
    assert res == {
        "systems": 2,
        "eligible": 1,
        "violations": 1,
        "y_ties": 0,
        "witness": {"winner": "HighX", "loser": "LowX", "gain": 1000, "loss": 1000},
        "next_margin": 1001,
        "survivors": 0,
    }
    vacuous = evaluate(rows, margin=1001)
    assert vacuous == {
        "systems": 2,
        "eligible": 0,
        "violations": 0,
        "y_ties": 0,
        "witness": None,
        "next_margin": 1001,
        "survivors": 0,
    }


def test_vacuous_studies():
    # All x identical.
    tied = [_row("A", 500, 100), _row("B", 500, 900), _row("C", 500, 100)]
    assert evaluate(tied, margin=1) == {
        "systems": 3,
        "eligible": 0,
        "violations": 0,
        "y_ties": 0,
        "witness": None,
        "next_margin": 1,
        "survivors": 0,
    }

    # Margin exceeds maximum x spread.
    narrow = [_row("A", 400, 900), _row("B", 450, 100)]
    assert evaluate(narrow, margin=51) == {
        "systems": 2,
        "eligible": 0,
        "violations": 0,
        "y_ties": 0,
        "witness": None,
        "next_margin": 51,
        "survivors": 0,
    }


def test_order_invariance_and_no_input_mutation():
    base = [
        _row("Delta", 300, 200),
        _row("Alpha", 100, 500),
        _row("Gamma", 300, 500),
        _row("Beta", 100, 500),
    ]
    expected = evaluate(base, margin=100)
    for perm in permutations(base):
        rows = [dict(r) for r in perm]
        snapshot = copy.deepcopy(rows)
        assert evaluate(rows, margin=100) == expected
        assert rows == snapshot

    rng = Random(99)
    large = [_row(f"S{i}", rng.randint(0, 1000), rng.randint(0, 1000)) for i in range(40)]
    ref = evaluate(large, margin=75)
    for _ in range(10):
        shuffled = copy.deepcopy(large)
        rng.shuffle(shuffled)
        before = copy.deepcopy(shuffled)
        assert evaluate(shuffled, margin=75) == ref
        assert shuffled == before


def test_valid_label_boundaries_and_unicode():
    long_label = "x" * 120
    rows = [
        _row(long_label, 0, 100),
        _row("Model A (v2)", 500, 500),
        _row("Modèle α", 1000, 1000),
    ]
    res = evaluate(rows, margin=1)
    assert res["systems"] == 3
    assert res["eligible"] == 3
    assert res["violations"] == 0


@pytest.mark.parametrize("bad_margin", [0, -1, 1002, True, False, 1.0, "1", None])
def test_invalid_margin(bad_margin):
    rows = [_row("A", 10, 20), _row("B", 30, 40)]
    with pytest.raises(ValueError, match="margin"):
        evaluate(rows, margin=bad_margin)


def test_margin_is_keyword_only():
    rows = [_row("A", 10, 20), _row("B", 30, 40)]
    with pytest.raises(TypeError):
        evaluate(rows, 10)  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_rows",
    [
        None,
        "AB",
        {"A": 1},
        (_row("A", 10, 20), _row("B", 30, 40)),
        [],
        [_row("A", 10, 20)],
        [_row(f"S{i}", i % 1001, i % 1001) for i in range(501)],
    ],
)
def test_invalid_rows_container_and_size(bad_rows):
    with pytest.raises(ValueError, match="rows"):
        evaluate(bad_rows, margin=1)


@pytest.mark.parametrize(
    "bad_row",
    [
        None,
        ["B", 20, 20],
        {"label": "B", "x": 20},
        {"label": "B", "y": 20},
        {"x": 20, "y": 20},
        {"label": "B", "x": 20, "y": 20, "z": 1},
    ],
)
def test_invalid_row_structure(bad_row):
    with pytest.raises(ValueError, match="row"):
        evaluate([_row("A", 10, 10), bad_row], margin=1)


@pytest.mark.parametrize(
    "bad_label",
    [
        None,
        123,
        True,
        b"B",
        "",
        " ",
        "   ",
        " B",
        "B ",
        " B ",
        "B\n",
        "\tB",
        "B\nC",
        "B\tC",
        "B\rC",
        "B\x00C",
        "B\x7fC",
        "B\u200bC",
        "B\u00a0C",
        "a" * 121,
    ],
)
def test_invalid_label(bad_label):
    with pytest.raises(ValueError, match="label"):
        evaluate([_row("A", 10, 10), _row(bad_label, 20, 20)], margin=1)


def test_duplicate_labels_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        evaluate([_row("Same", 10, 10), _row("Same", 20, 20)], margin=1)


@pytest.mark.parametrize("field", ["x", "y"])
@pytest.mark.parametrize("bad_val", [-1, 1001, True, False, 10.0, "10", None])
def test_invalid_scores(field: str, bad_val):
    bad = _row("B", 20, 20)
    bad[field] = bad_val
    with pytest.raises(ValueError, match=field):
        evaluate([_row("A", 10, 10), bad], margin=1)


def test_validation_runs_even_at_vacuous_margin():
    with pytest.raises(ValueError):
        evaluate([_row("A", 10, 10), _row("B", 1001, 20)], margin=1001)
