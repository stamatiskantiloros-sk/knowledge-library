"""Enumerate every within-table pair on a tenths-of-a-point score grid."""

from itertools import combinations


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def validate_rows(rows: list[dict]) -> None:
    """Check all coordinates and labels, including rows later excluded as repeats."""
    if type(rows) is not list or not 2 <= len(rows) <= 500:
        raise ValueError("expected 2..500 system rows")
    seen = set()
    for row in rows:
        if type(row) is not dict or set(row) != {"label", "x", "y"} or any(type(k) is not str for k in row):
            raise ValueError("expected row with exactly label, x, y")
        label = row["label"]
        if (
            type(label) is not str
            or not 1 <= len(label) <= 120
            or label.strip() != label
            or not label.isprintable()
        ):
            raise ValueError("expected distinct printable system labels")
        if label in seen:
            raise ValueError("duplicate system label")
        seen.add(label)
        for key in ("x", "y"):
            _integer(row[key], 0, 1000, key)


def evaluate(rows: list[dict], *, margin: int) -> dict:
    """Test x gain >= margin implies y does not fall. Ignore equal x."""
    _integer(margin, 1, 1001, "margin")
    validate_rows(rows)
    eligible = violations = ties = 0
    best = None
    gains = [0] * 1001
    for a, b in combinations(rows, 2):
        winner, loser = (a, b) if a["x"] > b["x"] else (b, a)
        gain = winner["x"] - loser["x"]
        if gain < margin:
            continue
        eligible += 1
        gains[gain] += 1
        loss = loser["y"] - winner["y"]
        if loss == 0:
            ties += 1
        elif loss > 0:
            violations += 1
            candidate = (-gain, -loss, winner["label"], loser["label"])
            if best is None or candidate < best:
                best = candidate

    witness = None
    revised = margin
    if best:
        dx, dy, high, low = best
        witness = {"winner": high, "loser": low, "gain": -dx, "loss": -dy}
        revised = 1 - dx
    return {
        "systems": len(rows),
        "eligible": eligible,
        "violations": violations,
        "y_ties": ties,
        "witness": witness,
        "next_margin": revised,
        "survivors": sum(gains[revised:]),
    }
