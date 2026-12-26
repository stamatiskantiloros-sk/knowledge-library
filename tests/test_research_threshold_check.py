"""Tests for knowlib.research.threshold_check."""

import copy

import pytest

from knowlib.research.threshold_check import check


def _row(label: str, x: int, y: int) -> dict:
    return {"label": label, "x": x, "y": y}


def _oracle(rows: list[dict], margin: int) -> dict:
    n = len(rows)
    eligible = 0
    violations = 0
    y_ties = 0
    witness = None
    best_rank = None

    for w in rows:
        for l in rows:
            gain = w["x"] - l["x"]
            if gain >= margin:
                eligible += 1
                if w["y"] == l["y"]:
                    y_ties += 1
                elif w["y"] < l["y"]:
                    violations += 1
                    loss = l["y"] - w["y"]
                    rank = (-gain, -loss, w["label"], l["label"])
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        witness = {
                            "winner": w["label"],
                            "loser": l["label"],
                            "gain": gain,
                            "loss": loss,
                        }

    next_margin = margin if witness is None else max(margin, 1 + witness["gain"])
    survivors = sum(1 for w in rows for l in rows if w["x"] - l["x"] >= next_margin)
    return {
        "systems": n,
        "eligible": eligible,
        "violations": violations,
        "y_ties": y_ties,
        "witness": witness,
        "next_margin": next_margin,
        "survivors": survivors,
    }


def test_valid_with_violations_ties_and_survivors() -> None:
    rows = [
        _row("alpha", 100, 500),
        _row("beta", 150, 480),
        _row("gamma", 150, 500),
        _row("delta", 260, 600),
    ]
    margin = 50
    expected = {
        "systems": 4,
        "eligible": 5,
        "violations": 1,
        "y_ties": 1,
        "witness": {"winner": "beta", "loser": "alpha", "gain": 50, "loss": 20},
        "next_margin": 51,
        "survivors": 3,
    }
    assert expected == _oracle(rows, margin)
    check(rows, margin, expected)


def test_vacuous_no_eligible_pairs() -> None:
    rows = [_row("a", 100, 900), _row("b", 120, 100), _row("c", 120, 200)]
    result = {
        "systems": 3,
        "eligible": 0,
        "violations": 0,
        "y_ties": 0,
        "witness": None,
        "next_margin": 21,
        "survivors": 0,
    }
    assert result == _oracle(rows, 21)
    check(rows, 21, result)


def test_max_margin_1001_and_extreme_violation_gain_1000() -> None:
    rows = [_row("low", 0, 1000), _row("high", 1000, 0)]
    # Vacuous at margin 1001
    check(rows, 1001, _oracle(rows, 1001))
    # Violation gain 1000 pushes next_margin to 1001 with 0 survivors
    res = _oracle(rows, 1)
    assert res["next_margin"] == 1001
    assert res["survivors"] == 0
    check(rows, 1, res)


def test_no_violations_with_y_ties() -> None:
    rows = [_row("a", 0, 200), _row("b", 50, 200), _row("c", 100, 250)]
    res = _oracle(rows, 50)
    assert res["eligible"] == 3
    assert res["violations"] == 0
    assert res["y_ties"] == 1
    assert res["witness"] is None
    assert res["next_margin"] == 50
    assert res["survivors"] == 3
    check(rows, 50, res)


def test_witness_tiebreak_order_gain_loss_winner_loser() -> None:
    # 1. Gain wins over larger loss
    rows_gain = [
        _row("l_biggain", 0, 500),
        _row("l_bigloss", 10, 900),
        _row("w_smallgain", 60, 0),
        _row("w_biggain", 80, 499),
    ]
    res_gain = _oracle(rows_gain, 50)
    assert res_gain["witness"] == {
        "winner": "w_biggain",
        "loser": "l_biggain",
        "gain": 80,
        "loss": 1,
    }
    check(rows_gain, 50, res_gain)

    # 2. Loss breaks tie on gain (equal x clusters keep every gain == 10)
    rows_loss_eq = [
        _row("a_loser", 10, 500),
        _row("b_loser", 10, 600),
        _row("y_winner", 20, 490),  # vs b_loser: loss 110; vs a_loser: loss 10
        _row("z_winner", 20, 480),  # vs b_loser: loss 120; vs a_loser: loss 20
    ]
    res_loss_eq = _oracle(rows_loss_eq, 10)
    assert res_loss_eq["witness"] == {
        "winner": "z_winner",
        "loser": "b_loser",
        "gain": 10,
        "loss": 120,
    }
    check(rows_loss_eq, 10, res_loss_eq)

    # 3. Winner label breaks tie on gain and loss
    rows_winner = [
        _row("l1", 10, 500),
        _row("w_b", 20, 400),
        _row("w_a", 20, 400),
    ]
    res_winner = _oracle(rows_winner, 10)
    assert res_winner["witness"] == {
        "winner": "w_a",
        "loser": "l1",
        "gain": 10,
        "loss": 100,
    }
    check(rows_winner, 10, res_winner)

    # 4. Loser label breaks tie on gain, loss, and winner label
    rows_loser = [
        _row("l_b", 10, 500),
        _row("l_a", 10, 500),
        _row("w1", 20, 400),
    ]
    res_loser = _oracle(rows_loser, 10)
    assert res_loser["witness"] == {
        "winner": "w1",
        "loser": "l_a",
        "gain": 10,
        "loss": 100,
    }
    check(rows_loser, 10, res_loser)


def test_500_row_boundary_and_oracle_match() -> None:
    rows = [_row(f"m-{i:03d}", (i * 17) % 1001, (i * 31) % 1001) for i in range(500)]
    res = _oracle(rows, 500)
    check(rows, 500, res)


def test_result_tampering_rejected() -> None:
    rows = [_row("a", 10, 500), _row("b", 20, 450), _row("c", 50, 600)]
    valid = _oracle(rows, 10)
    check(rows, 10, valid)

    for key in ("systems", "eligible", "violations", "y_ties", "next_margin", "survivors"):
        tampered = copy.deepcopy(valid)
        tampered[key] = valid[key] + 1
        with pytest.raises(ValueError):
            check(rows, 10, tampered)

        as_float = copy.deepcopy(valid)
        as_float[key] = float(valid[key])
        with pytest.raises(ValueError):
            check(rows, 10, as_float)

    # Bool masquerading as int (e.g. violations == 1 vs True)
    bool_tampered = copy.deepcopy(valid)
    bool_tampered["violations"] = True
    with pytest.raises(ValueError):
        check(rows, 10, bool_tampered)

    # Extra/missing result keys
    extra = copy.deepcopy(valid)
    extra["extra"] = 0
    with pytest.raises(ValueError):
        check(rows, 10, extra)

    missing = copy.deepcopy(valid)
    del missing["survivors"]
    with pytest.raises(ValueError):
        check(rows, 10, missing)

    # Witness tampering
    for wkey, bad_val in [
        ("winner", "c"),
        ("loser", "b"),
        ("gain", 11),
        ("loss", 51),
        ("gain", 10.0),
        ("loss", True),
        ("gain", 0),
        ("loss", 0),
    ]:
        tampered = copy.deepcopy(valid)
        tampered["witness"][wkey] = bad_val
        with pytest.raises(ValueError):
            check(rows, 10, tampered)

    none_witness = copy.deepcopy(valid)
    none_witness["witness"] = None
    with pytest.raises(ValueError):
        check(rows, 10, none_witness)

    extra_w = copy.deepcopy(valid)
    extra_w["witness"]["extra"] = 1
    with pytest.raises(ValueError):
        check(rows, 10, extra_w)

    missing_w = copy.deepcopy(valid)
    del missing_w["witness"]["loss"]
    with pytest.raises(ValueError):
        check(rows, 10, missing_w)

    # Unexpected non-None witness when there are no violations
    clean_rows = [_row("a", 10, 100), _row("b", 20, 200)]
    clean_res = _oracle(clean_rows, 10)
    clean_res["witness"] = {"winner": "b", "loser": "a", "gain": 10, "loss": 1}
    with pytest.raises(ValueError):
        check(clean_rows, 10, clean_res)

    # Bool masquerading as 0 / 1 in clean result
    clean_bool = _oracle(clean_rows, 10)
    clean_bool["violations"] = False
    with pytest.raises(ValueError):
        check(clean_rows, 10, clean_bool)

    clean_bool2 = _oracle(clean_rows, 10)
    clean_bool2["eligible"] = True
    with pytest.raises(ValueError):
        check(clean_rows, 10, clean_bool2)

    # Non-dict result
    with pytest.raises(ValueError):
        check(rows, 10, [])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_rows",
    [
        [],
        [_row("only", 1, 2)],
        [_row(f"m{i}", i % 1001, i % 1001) for i in range(501)],
        (_row("a", 1, 2), _row("b", 2, 3)),
        [_row("a", 1, 2), _row("a", 2, 3)],
        [_row("", 1, 2), _row("b", 2, 3)],
        [_row(" a", 1, 2), _row("b", 2, 3)],
        [_row("a ", 1, 2), _row("b", 2, 3)],
        [_row("a\nb", 1, 2), _row("b", 2, 3)],
        [_row("a\tb", 1, 2), _row("b", 2, 3)],
        [_row("a\x7fb", 1, 2), _row("b", 2, 3)],
        [_row("a" * 121, 1, 2), _row("b", 2, 3)],
        [_row(123, 1, 2), _row("b", 2, 3)],  # type: ignore[arg-type]
        [_row("a", True, 2), _row("b", 2, 3)],
        [_row("a", 1, False), _row("b", 2, 3)],
        [_row("a", -1, 2), _row("b", 2, 3)],
        [_row("a", 1001, 2), _row("b", 2, 3)],
        [_row("a", 1, -1), _row("b", 2, 3)],
        [_row("a", 1, 1001), _row("b", 2, 3)],
        [_row("a", 1.0, 2), _row("b", 2, 3)],
        [{"label": "a", "x": 1, "y": 2, "z": 3}, _row("b", 2, 3)],
        [{"label": "a", "x": 1}, _row("b", 2, 3)],
        ["not-a-dict", _row("b", 2, 3)],
    ],
)
def test_malformed_rows_rejected(bad_rows: object) -> None:
    dummy = {
        "systems": 2,
        "eligible": 0,
        "violations": 0,
        "y_ties": 0,
        "witness": None,
        "next_margin": 1,
        "survivors": 0,
    }
    with pytest.raises(ValueError):
        check(bad_rows, 1, dummy)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_margin", [0, -1, 1002, True, False, 1.0, "1", None])
def test_malformed_margin_rejected(bad_margin: object) -> None:
    rows = [_row("a", 1, 2), _row("b", 2, 3)]
    dummy = _oracle(rows, 1)
    with pytest.raises(ValueError):
        check(rows, bad_margin, dummy)  # type: ignore[arg-type]


def test_subclass_str_key_and_int_rejected() -> None:
    class WeirdStr(str):
        pass

    class WeirdInt(int):
        pass

    rows = [_row("a", 10, 100), _row("b", 20, 200)]
    valid = _oracle(rows, 10)
    check(rows, 10, valid)

    bad_key_row = [{WeirdStr("label"): "a", "x": 10, "y": 100}, _row("b", 20, 200)]
    with pytest.raises(ValueError):
        check(bad_key_row, 10, valid)

    bad_int_row = [_row("a", WeirdInt(10), 100), _row("b", 20, 200)]
    with pytest.raises(ValueError):
        check(bad_int_row, 10, valid)

    bad_key_res = dict(valid)
    del bad_key_res["systems"]
    bad_key_res[WeirdStr("systems")] = 2
    with pytest.raises(ValueError):
        check(rows, 10, bad_key_res)

    bad_int_res = dict(valid)
    bad_int_res["systems"] = WeirdInt(2)
    with pytest.raises(ValueError):
        check(rows, 10, bad_int_res)

    # Label length exactly 120 is accepted; internal spaces accepted
    rows_120 = [_row("a" * 118 + " b", 10, 100), _row("c", 20, 200)]
    check(rows_120, 10, _oracle(rows_120, 10))
