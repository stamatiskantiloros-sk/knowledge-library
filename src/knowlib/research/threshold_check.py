"""Independent threshold-monotonicity checker for finite research tables."""

from bisect import bisect_left

_ROW_KEYS = frozenset(("label", "x", "y"))
_RESULT_KEYS = frozenset(("systems", "eligible", "violations", "y_ties", "witness", "next_margin", "survivors"))
_WITNESS_KEYS = frozenset(("winner", "loser", "gain", "loss"))


def _require_int(value: object, name: str, lo: int, hi: int) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an int")
    if value < lo or value > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return value


def _require_exact_keys(mapping: object, expected: frozenset[str], name: str) -> dict:
    if type(mapping) is not dict:
        raise ValueError(f"{name} must be a dict")
    if len(mapping) != len(expected) or not all(type(k) is str for k in mapping) or mapping.keys() != expected:
        raise ValueError(f"{name} must have exact keys {sorted(expected)}")
    return mapping


def _validate_rows(rows: object) -> list[tuple[str, int, int]]:
    if type(rows) is not list:
        raise ValueError("rows must be a list")
    if not (2 <= len(rows) <= 500):
        raise ValueError("rows must contain between 2 and 500 items")

    parsed: list[tuple[str, int, int]] = []
    seen_labels: set[str] = set()
    for idx, raw in enumerate(rows):
        row = _require_exact_keys(raw, _ROW_KEYS, f"rows[{idx}]")
        label = row["label"]
        if type(label) is not str:
            raise ValueError(f"rows[{idx}].label must be a str")
        if not (1 <= len(label) <= 120) or label != label.strip() or not label.isprintable():
            raise ValueError(f"rows[{idx}].label must be nonempty, stripped, printable, and <= 120 chars")
        if label in seen_labels:
            raise ValueError(f"duplicate label: {label!r}")
        seen_labels.add(label)

        x = _require_int(row["x"], f"rows[{idx}].x", 0, 1000)
        y = _require_int(row["y"], f"rows[{idx}].y", 0, 1000)
        parsed.append((label, x, y))
    return parsed


def _compute(parsed: list[tuple[str, int, int]], margin: int) -> dict:
    ordered = sorted(parsed, key=lambda item: (item[1], item[0]))
    xs = [item[1] for item in ordered]
    n = len(ordered)

    eligible = 0
    violations = 0
    y_ties = 0
    best_key: tuple[int, int, str, str] | None = None
    witness: dict | None = None

    for llabel, lx, ly in ordered:
        start = bisect_left(xs, lx + margin)
        eligible += n - start
        for j in range(start, n):
            wlabel, wx, wy = ordered[j]
            if wy == ly:
                y_ties += 1
            elif wy < ly:
                violations += 1
                gain = wx - lx
                loss = ly - wy
                key = (-gain, -loss, wlabel, llabel)
                if best_key is None or key < best_key:
                    best_key = key
                    witness = {"winner": wlabel, "loser": llabel, "gain": gain, "loss": loss}

    next_margin = margin if witness is None else max(margin, 1 + witness["gain"])
    survivors = sum(n - bisect_left(xs, lx + next_margin) for lx in xs)
    return {
        "systems": n,
        "eligible": eligible,
        "violations": violations,
        "y_ties": y_ties,
        "witness": witness,
        "next_margin": next_margin,
        "survivors": survivors,
    }


def check(rows: list[dict], margin: int, result: dict) -> None:
    """Validate inputs and verify result against the finite threshold hypothesis."""
    parsed = _validate_rows(rows)
    valid_margin = _require_int(margin, "margin", 1, 1001)
    checked = _require_exact_keys(result, _RESULT_KEYS, "result")
    expected = _compute(parsed, valid_margin)

    for key in ("systems", "eligible", "violations", "y_ties", "next_margin", "survivors"):
        val = checked[key]
        if type(val) is not int or val != expected[key]:
            raise ValueError(f"result[{key!r}] mismatch")

    actual_witness = checked["witness"]
    expected_witness = expected["witness"]
    if expected_witness is None:
        if actual_witness is not None:
            raise ValueError("result['witness'] must be None when there are no violations")
    else:
        w = _require_exact_keys(actual_witness, _WITNESS_KEYS, "result['witness']")
        if type(w["winner"]) is not str or type(w["loser"]) is not str:
            raise ValueError("witness labels must be str")
        _require_int(w["gain"], "result['witness']['gain']", 1, 1000)
        _require_int(w["loss"], "result['witness']['loss']", 1, 1000)
        if w != expected_witness:
            raise ValueError("result['witness'] mismatch")
