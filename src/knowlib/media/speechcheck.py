"""Speech cross-check: a second speech model, from another family, on the same audio.

The transcript (Cohere Transcribe 2 by default, Whisper before 2026-12-10) stays the transcript:
citations, timestamps and slide alignment hang off it. A second model (NVIDIA Parakeet, through
mlx-audio, on this Mac) transcribes the recording again, and every transcript segment is compared with
what Parakeet heard in the same seconds. (Names inside this module still say "Whisper" for the
transcript's side: `c["whisper"]` is the transcript's words, whichever model wrote them.) Where the two differ on a name, a
number or a negation, the lecture file gets a "Speech check" line under that passage, so the writer
rereads it (and confirms it from a slide or document) and the reviewer is warned.

The two models mostly fail in different places (tested on a Lecture 2 of Financial Management,
2026-11-24: each of Whisper turbo, large-v3 and Parakeet got passages the others missed). Any two
disagree on 20-30% of words in classroom audio, mostly fillers and small words, so only the words
that cost a note are compared.
"""
from __future__ import annotations

import bisect
import difflib
import gc
import re
from collections import Counter
from pathlib import Path

from ..contract import stage

PACKAGES = {"parakeet": "mlx-audio", "cohere": "mlx-audio"}

# ---- the second transcription ------------------------------------------------------------------


def _parakeet(wav: Path, lang: str | None, cc: dict) -> list[dict]:
    from mlx_audio.stt.utils import load_model
    model_id = cc["model"] if lang == "en" else cc.get("model_other_languages") or cc["model"]
    model = load_model(model_id)
    r = model.generate(str(wav), chunk_duration=float(cc.get("chunk_s", 120)),
                       overlap_duration=float(cc.get("overlap_s", 15)))
    words: list[dict] = []
    for s in r.sentences:
        for k, t in enumerate(s.tokens):
            text = t.text
            if words and k and not text.startswith(" "):      # a subword or punctuation: same word
                words[-1]["word"] += text
                words[-1]["end"] = float(t.end)
            else:
                words.append({"start": float(t.start), "end": float(t.end), "word": text.strip()})
    del model
    gc.collect()
    return [w for w in words if w["word"]]


class _Words(list):
    """A backend's words, with what it wants recorded in the provenance."""
    notes: dict = {}


COHERE_LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}


def cohere_chunks(wav: Path, lang: str | None, model_id: str, mode: str = "verbatim") -> tuple[list[dict], int]:
    """Cohere Transcribe 2 or Transcribe 2 Nano (Apache 2.0), through mlx-audio 0.6.10 or later, on
    this Mac. It takes a language and a transcript mode (verbatim keeps fillers, clean drops them) and
    nothing else: no glossary. It cuts long audio near quiet points about every 35 seconds: the chunks,
    [{start, end, text, words}], with word times in the whole recording, and how many chunks it could
    not time (those keep their text and have no words)."""
    import importlib.util
    if importlib.util.find_spec("mlx_audio.stt.models.cohere_asr_v2") is None:
        raise ImportError("Cohere Transcribe 2 needs mlx-audio 0.6.10 or later")
    if lang and lang not in COHERE_LANGUAGES:
        raise ValueError(f"Cohere Transcribe 2 does not cover the language '{lang}'")
    from mlx_audio.stt import load
    from mlx_audio.stt.models.cohere_asr_v2.alignment import WordAligner
    model = load(model_id)
    # mlx-audio raises out of generate() when it cannot time one chunk's words, and the whole recording
    # would be lost: such a chunk keeps its text, gets no words, and is counted.
    align, untimed = WordAligner.align, []

    def guarded(self, text, *args, **kw):
        try:
            return align(self, text, *args, **kw)
        except ValueError as e:
            untimed.append(str(e))
            return []
    WordAligner.align = guarded
    try:
        r = model.generate(str(wav), language=lang or "auto", transcript_mode=mode, word_timestamps=True)
    finally:
        WordAligner.align = align
    chunks = [{"start": float(c["start"]), "end": float(c["end"]), "text": str(c.get("text") or "").strip(),
               "words": [{"start": float(w["start"]), "end": float(w["end"]), "word": str(w["word"]).strip()}
                         for w in c.get("words") or [] if str(w["word"]).strip()]}
              for c in r.segments or []]
    del model
    gc.collect()
    return chunks, len(untimed)


def _cohere(wav: Path, lang: str | None, cc: dict) -> list[dict]:
    chunks, untimed = cohere_chunks(wav, lang, cc["model"] if lang == "en" else cc.get("model_other_languages")
                                    or cc["model"], cc.get("transcript_mode", "verbatim"))
    words = _Words(w for c in chunks for w in c["words"])
    words.notes = {"chunks": len(chunks), "chunks_without_word_times": untimed or None}
    return words


def _mock(wav: Path, lang, cc: dict) -> list[dict]:
    return []


BACKENDS = {"parakeet": _parakeet, "cohere": _cohere, "mock": _mock}


def second_transcript(wav: Path, lang: str | None, cc: dict) -> tuple[list[dict], dict]:
    words = BACKENDS[cc["backend"]](wav, lang, cc)
    model = cc["model"] if lang == "en" else cc.get("model_other_languages") or cc["model"]
    return list(words), stage(cc["backend"], model=model, package=PACKAGES.get(cc["backend"]), words=len(words),
                              **getattr(words, "notes", {}))


# ---- comparison ------------------------------------------------------------------------------

FILLERS = {"uh", "um", "erm", "ah", "eh", "hmm", "mm"}
NEGATIONS = {"not", "no", "never", "without", "nobody", "nothing", "none", "neither", "nor", "cannot"}
SCALES = {"thousand", "million", "billion", "trillion", "percent", "%"}
_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_ORD = {"first": "one", "second": "two", "third": "three", "fifth": "five", "eighth": "eight", "ninth": "nine",
        "twelfth": "twelve"}
# capitalised words that are not names (sentence starts are skipped anyway)
_COMMON = set("""I I'm I'll I've I'd Okay OK Yes Yeah No The What This That These Those There Then Do Does You And But
So Why How When Where Who Which Can Because If Now Let We He She It They My Our Your His Her Mr Mrs Ms Dr Sir
Professor Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July
August September October November December English Greek""".split())


_NUMBER = set(_UNITS) | set(_TENS) | set(_ORD) | {"hundred", "thousand"} | \
    {w + "th" for w in _UNITS} | {w[:-1] + "ieth" for w in _TENS}


def _num_word(w: str) -> bool:
    parts = re.sub(r"[^a-z-]", "", w.lower()).split("-")
    return bool(parts[0]) and all(p in _NUMBER for p in parts)


def _number(ws: list[str]) -> str:
    """'three hundred and fifteen' -> '315', 'twenty-first' -> '21', 'two thousand thirteen' -> '2013'."""
    total = cur = 0
    for w in (p for x in ws for p in re.sub(r"[^a-z-]", "", x.lower()).split("-")):
        w = _ORD.get(w, w)
        if w.endswith("ieth"):
            w = w[:-4] + "y"
        elif w.endswith("th") and w[:-2] in _UNITS:
            w = w[:-2]
        if w in _UNITS:
            cur += _UNITS[w]
        elif w in _TENS:
            cur += _TENS[w]
        elif w == "hundred":
            cur = (cur or 1) * 100
        elif w == "thousand":
            total, cur = total + (cur or 1) * 1000, 0
    return str(total + cur)


def normalise(text: str) -> list[str]:
    """Words for comparing: lower case, no punctuation or fillers, digits for numbers ('$215' -> '215',
    '21st' -> '21', '1,300' -> '1300'), "isn't" -> 'is not', '%' -> 'percent'."""
    t = text.lower().replace("n't", " not").replace("%", " percent")
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"'s\b", "", t)
    ws = [w for w in re.findall(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?(?:st|nd|rd|th)?", t) if w not in FILLERS]
    return [re.sub(r"^(\d+)(st|nd|rd|th)$", r"\1", w) for w in ws]


def significant(word: str, display: str, at_start: bool, glossary: set[str]) -> bool:
    """A number, a negation, a scale word, a glossary term or a capitalised word mid-sentence."""
    if re.fullmatch(r"\d+(\.\d+)?", word) or word in NEGATIONS or word in SCALES or word in glossary:
        return True
    core = re.sub(r"^\W+|\W+$", "", display)
    return bool(core[:1].isupper() and not at_start and core not in _COMMON and len(core) > 1)


def _words(text: str, glossary: set[str]) -> list[dict]:
    """The text as words: {raw (as written), k (which written word), i (where it starts, counting the
    text's space-separated words), n (normalised), sig (a word that matters)}. A spelled number
    ('three hundred and fifteen') is one word, so it compares equal to '315'."""
    raws, out, start, i, k = text.split(), [], True, 0, 0
    while i < len(raws):
        j = i
        while j < len(raws) and (_num_word(raws[j]) or (j > i and re.sub(r"\W", "", raws[j].lower()) == "and"
                                                         and re.sub(r"\W", "", raws[j - 1].lower()) in ("hundred", "thousand"))):
            j += 1
            if re.search(r"[.,;:?!]$", raws[j - 1]):
                break
        while j > i and re.sub(r"\W", "", raws[j - 1].lower()) == "and":
            j -= 1
        if j > i:
            raw, ns = " ".join(raws[i:j]), [_number(raws[i:j])]
        else:
            raw, ns, j = raws[i], normalise(raws[i]), i + 1
        for n in ns:
            out.append({"raw": raw, "k": k, "i": i, "n": n, "sig": significant(n, raw, start, glossary)})
        k += 1
        start, i = bool(re.search(r"[.?!][\"')]*$", raw)), j
    return out


_SMALL = set("a an and as at by for from in of on or the to with".split())


def _glossary_words(glossary: list[str] | None) -> set[str]:
    """The words of the glossary terms, without the small words inside a term ('yield to maturity',
    'On the Road'): those are in every sentence and are not words that matter."""
    return {n for t in (glossary or []) for n in normalise(t)} - _SMALL


def _window(words: list[dict], start: float, end: float) -> str:
    return " ".join(w["word"] for w in words if start <= (w["start"] + w["end"]) / 2 < end)


def _context(ws: list[dict], i: int, j: int, pad: int = 3) -> str:
    """The words i..j with `pad` written words either side; a word that normalised into two
    ('don't' -> 'do not') is shown once."""
    a, b = max(0, i - pad), min(len(ws), j + pad)
    shown, last = [], None
    for w in ws[a:b]:
        if w["k"] != last:
            shown.append(w["raw"])
            last = w["k"]
    return ("…" if a > 0 else "") + " ".join(shown).strip() + ("…" if b < len(ws) else "")


def _same(sa: list[str], sb: list[str]) -> bool:
    """The words that matter agree, allowing spelling variants of a name ('Manos'/'Manus');
    numbers must match exactly."""
    if sorted(sa) == sorted(sb):
        return True
    if len(sa) != len(sb):
        return False
    for x, y in zip(sa, sb):
        if x == y:
            continue
        if re.search(r"\d", x + y) or x in NEGATIONS or y in NEGATIONS or x in SCALES or y in SCALES:
            return False
        if difflib.SequenceMatcher(None, x, y).ratio() < 0.8:
            return False
    return True


def _merge(ops: list[tuple], gap: int = 3) -> list[tuple]:
    """Differences a few words apart become one passage."""
    out: list[list] = []
    for tag, i1, i2, j1, j2 in ops:
        if out and i1 - out[-1][2] <= gap and j1 - out[-1][4] <= gap:
            out[-1][2], out[-1][4], out[-1][0] = i2, j2, "replace"
        else:
            out.append([tag, i1, i2, j1, j2])
    return [tuple(o) for o in out]


def compare(segs: list[dict], words: list[dict], glossary: list[str] | None = None,
            max_per_segment: int = 2) -> dict[int, list[dict]]:
    """{index of a Whisper segment: [{start, whisper, other}]} where the second model heard a
    different name, number or negation in the same seconds."""
    gl = _glossary_words(glossary)
    out: dict[int, list[dict]] = {}
    for idx, s in enumerate(segs):
        other = _window(words, s["start"], s["end"])
        a, b = _words(s["text"], gl), _words(other, gl)
        if not a or not b:
            continue
        sm = difflib.SequenceMatcher(None, [w["n"] for w in a], [w["n"] for w in b], autojunk=False)
        found = []
        ops = [op for op in sm.get_opcodes() if op[0] != "equal" and not (    # words cut at the window's edge
            op[0] != "replace" and (op[1] == 0 or op[2] == len(a)) and (op[3] == 0 or op[4] == len(b)))]
        for tag, i1, i2, j1, j2 in _merge(ops):
            sa = [w["n"] for w in a[i1:i2] if w["sig"]]
            sb = [w["n"] for w in b[j1:j2] if w["sig"]]
            if not sa and not sb or _same(sa, sb):
                continue
            found.append({"start": s["start"], "whisper": _context(a, i1, i2), "other": _context(b, j1, j2),
                          "differs": [sa, sb]})
        if found:
            out[idx] = found[:max_per_segment]
    return out


def _mid(w: dict) -> float:
    return (w["start"] + w["end"]) / 2


def _shown(text: str, most: int = 40, keep: int = 30, longest: int = 40) -> str:
    """A passage for a line in the lecture file: a long one cut after `keep` words, and a runaway word
    (a loop: 'Kwepparararara…') cut too."""
    ws = [w if len(w) <= longest else w[:longest] + "…" for w in text.split()]
    return " ".join(ws) if len(ws) <= most else " ".join(ws[:keep]) + f" … ({len(ws)} words in all)"


def between(segs: list[dict], words: list[dict], glossary: list[str] | None = None) -> dict[int, list[dict]]:
    """{index of a Whisper segment: [{start, after, whisper, other, differs, gap?}]} where the second model
    heard, in the seconds between that segment and the next, where Whisper has no text, a name, number
    or negation that Whisper has not there. compare() never sees those seconds: it looks inside each
    segment. Whisper can leave words out between two segments (measured 2026-12-08 with
    hallucination_silence_s on: three joins of a 228-second test recording, one of them the 'not' of a
    sentence; in six real lectures, whole sentences).

    The two segments either side and everything the second model heard from the start of the first to
    the end of the second are lined up word by word, so a word the two models only timed differently
    is not a difference. `start` is where the seconds without text begin (`after` the segment, which
    is what the key says). `gap`, their length, is set
    when the second model has at least two words more than Whisper at that place: words may be missing
    from the transcript, and the line in the lecture file says so. Without it the two heard about as
    many words and differ on one that matters, as in compare()."""
    gl = _glossary_words(glossary)
    order = sorted(words, key=_mid)
    mids = [_mid(w) for w in order]

    def heard(t0: float, t1: float) -> list[str]:
        return [x for w in order[bisect.bisect_left(mids, t0):bisect.bisect_left(mids, t1)] for x in w["word"].split()]
    out: dict[int, list[dict]] = {}
    for idx, (p, q) in enumerate(zip(segs, segs[1:])):
        if q["start"] <= p["end"]:
            continue
        gap = heard(p["end"], q["start"])
        if not gap:
            continue
        before = heard(p["start"], p["end"])
        a = _words(p["text"] + " " + q["text"], gl)
        b = _words(" ".join(before + gap + heard(q["start"], q["end"])), gl)
        lo, hi = len(before), len(before) + len(gap)
        sm = difflib.SequenceMatcher(None, [w["n"] for w in a], [w["n"] for w in b], autojunk=False)
        found = []
        for tag, i1, i2, j1, j2 in _merge([op for op in sm.get_opcodes() if op[0] != "equal"]):
            sa = [w["n"] for w in a[i1:i2] if w["sig"]]
            sb = [w["n"] for w in b[j1:j2] if w["sig"]]
            # a word that matters, heard in the seconds without text, that Whisper has not at this place
            if not any(w["sig"] and lo <= w["i"] < hi and not _count(w["n"], sa) for w in b[j1:j2]):
                continue
            f = {"start": p["end"], "after": True, "whisper": _shown(_context(a, i1, i2)),
                 "other": _shown(_context(b, j1, j2)), "differs": [sa, sb]}
            if len({w["k"] for w in b[j1:j2]}) - len({w["k"] for w in a[i1:i2]}) >= 2:
                f["gap"] = round(q["start"] - p["end"], 1)
            found.append(f)
        if found:
            out[idx] = found
    return out


def disagreements(segs: list[dict], words: list[dict], glossary: list[str] | None = None) -> dict[int, list[dict]]:
    """compare() and between() together: per Whisper segment, what the second model heard differently in
    its seconds, then what it heard after it where Whisper has no text."""
    out = compare(segs, words, glossary)
    for idx, found in between(segs, words, glossary).items():
        out[idx] = out.get(idx, []) + found
    return out


def check_line(ts: str, c: dict) -> str:
    """c["names"]: the model that wrote the transcript and the one that checked it (the ingestor sets them)."""
    first, other = c.get("names") or ("Whisper", "Parakeet")
    if "gap" in c:
        return (f'> [{ts}] **Speech check:** {first} left {c["gap"]:g} seconds without text inside "{c["whisper"]}"; '
                f'{other} heard "{c["other"]}". Words may be missing from the transcript: confirm names, '
                "numbers and negations here from a slide or document.")
    return (f'> [{ts}] **Speech check:** {first} heard "{c["whisper"]}"; {other} heard "{c["other"]}". '
            "Confirm names, numbers and negations here from a slide or document.")


# ---- a third model on trial --------------------------------------------------------------------
# transcription.trial, off by default. The lecture file is not changed: the result is a report in the
# work folder that says, for each passage where Whisper and the cross-check disagree, what the third
# model heard there and which of the two it agrees with.


def _count(x: str, ws: list[str]) -> int:
    """How often x is among the words. A number, a negation or a scale word must match exactly; a
    name also counts in another spelling ('Manos'/'Manus'), as in _same."""
    def exact(w: str) -> bool:
        return bool(re.search(r"\d", w)) or w in NEGATIONS or w in SCALES
    if exact(x):
        return ws.count(x)
    return sum(1 for y in ws if y == x or not exact(y) and difflib.SequenceMatcher(None, x, y).ratio() >= 0.8)


def sides_with(d: dict, a: list[str], b: list[str], c: list[str]) -> str:
    """Whom a third model agrees with at one disagreement: 'whisper', 'other' or 'unclear'. a, b and c
    are the three models' normalised words in the segment's seconds. For each word that matters and
    that only one of the two heard at the disagreement, the third model sides with the one whose count
    of that word in the segment it matches; anything else, or votes both ways, is 'unclear'."""
    if not c:
        return "unclear"
    sa, sb = Counter(d["differs"][0]), Counter(d["differs"][1])
    votes = set()
    for x in [*(sa - sb), *(sb - sa)]:
        na, nb, nc = _count(x, a), _count(x, b), _count(x, c)
        if na != nb:
            votes.add("whisper" if nc == na else "other" if nc == nb else "unclear")
    return votes.pop() if len(votes) == 1 else "unclear"


def trial(segs: list[dict], checks: dict[int, list[dict]], words_b: list[dict], words_c: list[dict],
          glossary: list[str] | None = None) -> dict:
    """The third model (words_c) against Whisper (segs) and the cross-check (words_b, whose
    disagreements with Whisper are `checks`): {disputed: [{segment, whisper, other, third, sides}],
    third_only: [{segment, whisper, third}]}. `third` under disputed is everything the third model
    heard in the segment's seconds (and the next segment's, for a passage found after the segment,
    where Whisper has no text: `after`, with `gap` when words may be missing). third_only are its own
    disagreements with Whisper, by the same rules as the cross-check, in segments the cross-check did
    not mark."""
    gl = _glossary_words(glossary)
    disputed = []
    for idx in sorted(checks):
        for d in checks[idx]:
            # found after the segment, where Whisper has no text (between()): this segment and the next
            s, e = segs[idx], segs[idx + 1] if d.get("after") else segs[idx]
            heard = _window(words_c, s["start"], e["end"])
            a, b, c = ([w["n"] for w in _words(t, gl)] for t in (
                s["text"] if e is s else s["text"] + " " + e["text"], _window(words_b, s["start"], e["end"]), heard))
            disputed.append({"segment": idx, "whisper": d["whisper"], "other": d["other"], "third": _shown(heard, 80, 70),
                             "sides": sides_with(d, a, b, c), "after": bool(d.get("after")), "gap": d.get("gap")})
    alone = disagreements(segs, words_c, glossary) if words_c else {}
    only = [{"segment": idx, "whisper": d["whisper"], "third": d["other"], "after": bool(d.get("after")),
             "gap": d.get("gap")} for idx in sorted(alone) if idx not in checks for d in alone[idx]]
    return {"disputed": disputed, "third_only": only}


def trial_summary(res: dict, names: tuple[str, str, str]) -> str:
    first, other, third = names
    n = Counter(r["sides"] for r in res["disputed"])

    def passages(k: int) -> str:
        return f"{k} passage" + ("" if k == 1 else "s")
    out = (f"of {passages(len(res['disputed']))} where {first} and {other} disagree, {third} agreed with {first} "
           f"in {n['whisper']}, with {other} in {n['other']}, and was unclear in {n['unclear']}"
           if res["disputed"] else f"no passages where {first} and {other} disagree")
    return out + f"; {passages(len(res['third_only']))} more where only {third} disagrees with {first}"


def trial_markdown(title: str, res: dict, voices: list[dict], ts) -> str:
    """The trial report. voices: the transcript's model, the cross-check, the third model, each {name, model, words,
    seconds (None if not timed), version}; ts(segment index, after) is the time the lecture file shows
    for a passage in that segment, or after it."""
    names = tuple(v["name"] for v in voices)
    first, other, third = names
    head = {"whisper": f"{third} agrees with {first}", "other": f"{third} agrees with {other}", "unclear": "unclear"}

    def cell(v, k):
        return "not timed" if k == "seconds" and v.get(k) is None else str(v.get(k) if v.get(k) is not None else "")
    lines = [f"# Speech trial: {title}", "",
             f"{third} is on trial as a third speech model (`transcription.trial`). The lecture file was written "
             f"from {first} and the {other} check as usual; nothing in it comes from {third}.", "",
             "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(voices)]
    lines += ["| " + label + " | " + " | ".join(cell(v, k) for v in voices) + " |"
              for label, k in (("model", "model"), ("package version", "version"), ("words heard", "words"),
                               ("seconds taken", "seconds"))]
    lost = voices[-1].get("untimed")
    if lost:
        lines += ["", f"{third} could not time the words of {lost} of its chunks of about 35 seconds: it has no words "
                  "there, so passages in those seconds count as unclear."]
    lines += ["", "Seconds include loading the model (and fetching it, the first time it is used); a model whose "
              "transcript came from the cache of an earlier run shows the time of that run."]
    lines += ["", "Result: " + trial_summary(res, names) + ".", "",
              "The verdicts are counted from the words that matter (numbers, negations, names) in each segment's "
              "seconds, by the rule in `media/speechcheck.py` (`sides_with`). They are a tally, not a judgement of "
              "who is right: read the passages, and settle each from a slide or document.", "",
              f"## Where {first} and {other} disagree", ""]
    def missing(r):
        return f" ({first} has no text for {r['gap']:g} seconds here: words may be missing)" if r.get("gap") else ""
    for r in res["disputed"]:
        lines += [f"### [{ts(r['segment'], r.get('after'))}] {head[r['sides']]}{missing(r)}", "",
                  f'- {first}: "{r["whisper"]}"', f'- {other}: "{r["other"]}"',
                  f'- {third}, in the same seconds: "{r["third"]}"', ""]
    if not res["disputed"]:
        lines += ["None.", ""]
    lines += [f"## Where only {third} disagrees with {first}", ""]
    lines += [f'- [{ts(r["segment"], r.get("after"))}] {first}: "{r["whisper"]}"; {third}: "{r["third"]}"{missing(r)}'
              for r in res["third_only"]]
    if not res["third_only"]:
        lines += ["None."]
    return "\n".join(lines) + "\n"
