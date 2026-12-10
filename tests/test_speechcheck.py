"""The speech cross-check: comparing Whisper's segments with a second model's words."""
from knowlib.ingestors.media import _paragraphs
from knowlib.media import speechcheck as sc
from knowlib import privacy


def _words(text: str, start: float, step: float = 0.3) -> list[dict]:
    return [{"start": start + i * step, "end": start + (i + 1) * step, "word": w} for i, w in enumerate(text.split())]


def test_normalise_numbers_and_negations():
    assert sc.normalise("It isn't $1,300 on the 21st.") == ["it", "is", "not", "1300", "on", "the", "21"]
    assert sc.normalise("Nvidia's 50%") == ["nvidia", "50", "percent"]
    assert [w["n"] for w in sc._words("a shortfall of three hundred and fifteen billion", set())] == \
        ["a", "shortfall", "of", "315", "billion"]
    assert [w["n"] for w in sc._words("in two thousand thirteen.", set())] == ["in", "2013"]
    assert [w["n"] for w in sc._words("the twenty-first of October", set())] == ["the", "21", "of", "october"]


def test_compare_flags_what_matters():
    seg = {"start": 0.0, "end": 3.0, "text": "it drops close to 50% today"}
    words = _words("it drops close to 30% today", 0.0, 0.5)
    out = sc.compare([seg], words)
    assert len(out[0]) == 1 and "50%" in out[0][0]["whisper"] and "30%" in out[0][0]["other"]


def test_compare_spelled_number_equals_digits():
    seg = {"start": 0.0, "end": 3.0, "text": "a shortfall of 300 billion for 2030"}
    assert sc.compare([seg], _words("a shortfall of three hundred billion for 2030", 0.0, 0.3)) == {}
    other = sc.compare([seg], _words("a shortfall of three hundred million for 2030", 0.0, 0.3))
    assert other and "million" in other[0][0]["other"]


def test_compare_names_but_not_spelling_variants_or_fillers():
    seg = {"start": 0.0, "end": 4.0, "text": "blah blah. The classic example is Steve Jobs, he said."}
    assert sc.compare([seg], _words("blah blah. The classic example is Steve Johnson, he said.", 0.0, 0.4))
    assert sc.compare([seg], _words("blah blah. uh The classic example is Steve Jobs, uh he said.", 0.0, 0.3)) == {}
    seg2 = {"start": 0.0, "end": 3.0, "text": "the opinion of Manos is that"}
    assert sc.compare([seg2], _words("the opinion of Manus is that", 0.0, 0.5)) == {}
    seg3 = {"start": 0.0, "end": 3.0, "text": "we did something great now"}
    assert sc.compare([seg3], _words("we didn't get something great now", 0.0, 0.5))


def test_compare_ignores_words_cut_at_the_edge():
    seg = {"start": 1.0, "end": 3.0, "text": "This is very important."}
    words = _words("Nvidia said. This is very important.", 0.0, 0.5)
    assert sc.compare([seg], words) == {}


def test_check_lines_under_their_paragraph_and_treated_as_speech():
    segs = [{"start": 0.0, "end": 5.0, "text": "Ask Maria about the 50% drop."}]
    checks = {0: [{"start": 0.0, "whisper": "…the 50% drop.", "other": "…the 30% drop."}]}
    out = _paragraphs(segs, 0, 10, checks=checks)
    assert out[0].startswith("[00:00]") and out[1].startswith("> [00:00] **Speech check:**")
    assert privacy.redact_speech(out[1] + " Maria", ["Maria"]).endswith("[a person]")
    spoken, _ = privacy._split_session("\n".join(out))
    assert "30% drop" in spoken


# ---- words Whisper leaves out between two segments ---------------------------------------------

def _join(before: str, lost: str, after: str, t0: float = 100.0, gap: float = 1.5):
    """Two Whisper segments with `gap` seconds without text between them, and a second model that
    heard the same words plus `lost` in those seconds."""
    step = 0.3
    t1 = t0 + step * len(before.split())
    t2 = t1 + gap
    segs = [{"start": t0, "end": t1, "text": before}, {"start": t2, "end": t2 + step * len(after.split()), "text": after}]
    n = max(len(lost.split()), 1)
    return segs, _words(before, t0, step) + _words(lost, t1, gap / n) + _words(after, t2, step)


def test_words_left_out_between_two_segments_are_found():
    # measured 2026-12-08 on a test recording: Whisper dropped "money. I am not saying" where two windows meet
    segs, words = _join("That number says nothing about what happens after the 4th year, and it ignores the time value of",
                        "money. I am not saying",
                        "you should never use it. I am saying you should never use it alone. Now leverage.")
    assert sc.compare(segs, words) == {}                  # inside the segments the two agree
    (f,) = sc.between(segs, words)[0]
    assert f["gap"] == 1.5 and f["after"] and f["differs"] == [[], ["not"]]
    assert f["whisper"] == "…time value of you should never…"
    assert f["other"] == "…time value of money. I am not saying you should never…"
    assert sc.disagreements(segs, words) == {0: [f]}
    line = sc.check_line("01:49", f)
    assert line.startswith('> [01:49] **Speech check:** Whisper left 1.5 seconds without text inside "…time value of you')
    assert 'Parakeet heard "…time value of money. I am not saying you should never…". Words may be missing' in line
    # a number, and a name
    segs, words = _join("the scrap cost is 2,000 euros.", "Now the scrap rate of 1% goes down to 0.8,", "there will be a cost.")
    assert sc.between(segs, words)[0][0]["differs"] == [[], ["1", "percent", "0.8"]]
    segs, words = _join("the most able models,", "such as those of Astra,", "so access controls matter.")
    assert sc.between(segs, words)[0][0]["differs"] == [[], ["astra"]]


def test_between_segments_only_what_matters_and_only_what_whisper_has_not():
    # words left out, but no name, number or negation among them: not a line (as inside a segment)
    segs, words = _join("At 16% it is not.", "Consider a project that costs", "2 million today and returns 600,000 a year.")
    assert sc.between(segs, words) == {}
    # the two models only timed a word differently: Whisper has it in the next segment
    segs = [{"start": 0.0, "end": 2.0, "text": "so it saves tax."}, {"start": 3.0, "end": 6.0, "text": "Nobody pays 22% for it."}]
    words = _words("so it saves tax.", 0.0, 0.5) + _words("Nobody pays", 2.2, 0.3) + _words("22% for it.", 3.0, 0.5)
    assert sc.between(segs, words) == {}
    # no seconds without text, or nothing heard in them
    segs = [{"start": 0.0, "end": 2.0, "text": "so it saves tax."}, {"start": 2.0, "end": 5.0, "text": "Nobody pays 22% for it."}]
    assert sc.between(segs, _words("so it saves tax. Nobody never pays 22% for it.", 0.0, 0.5)) == {}
    assert sc.between(*_join("so it saves tax.", "", "Nobody pays 22% for it.")) == {}
    # about as many words either side and one that matters differs: a passage heard differently, no 'gap'
    segs, words = _join("the airport in Athens was", "Glyfada", "a nightmare for them.")
    segs[0]["text"], segs[1]["text"] = "the airport in Athens was", "Glifin a nightmare for them."
    (f,) = sc.between(segs, words)[0]
    assert "gap" not in f and f["after"] and sc.check_line("00:10", f).startswith('> [00:10] **Speech check:** Whisper heard "')
    # a loop of Whisper's is not copied into the line at full length
    assert len(sc._shown("Kwepp" + "ar" * 400 + " okay")) < 60
    assert sc._shown(" ".join(["word"] * 59)).endswith("word … (59 words in all)")


def test_small_words_of_a_glossary_term_do_not_matter():
    seg = {"start": 0.0, "end": 3.0, "text": "we go to the bond market now"}
    words = _words("we go the bond market now", 0.0, 0.5)
    assert sc.compare([seg], words, ["yield to maturity", "On the Road"]) == {}
    assert sc._glossary_words(["yield to maturity", "On the Road", "WACC"]) == {"yield", "maturity", "road", "wacc"}
    assert sc.compare([{"start": 0.0, "end": 3.0, "text": "the yield is high today"}], _words("the field is high today", 0.0, 0.6),
                      ["yield to maturity"])


def test_line_for_words_between_segments_carries_the_time_they_begin():
    segs = [{"start": 60.0, "end": 70.0, "text": "That ignores the time value of"},       # ten seconds long
            {"start": 71.5, "end": 73.0, "text": "you should never use it."}]
    words = _words("That ignores the time value of", 60.0, 1.6) + _words("money. I am not saying", 70.0, 0.3) + \
        _words("you should never use it.", 71.5, 0.3)
    checks = sc.disagreements(segs, words)
    out = _paragraphs(segs, 0, 1000, checks=checks)
    assert out[0].startswith("[01:00]") and out[1].startswith("> [01:10] **Speech check:** Whisper left 1.5 seconds")
    spoken, _ = privacy._split_session("\n".join(out))
    assert "not saying" in spoken


# ---- a third model on trial (transcription.trial) ----------------------------------------------

def test_trial_says_whom_the_third_model_agrees_with():
    seg = {"start": 0.0, "end": 3.0, "text": "it drops close to 50% today"}
    b = _words("it drops close to 30% today", 0.0, 0.5)
    checks = sc.compare([seg], b)

    def sides(text):
        return [r["sides"] for r in sc.trial([seg], checks, b, _words(text, 0.0, 0.5))["disputed"]]
    assert sides("it drops close to fifty percent today") == ["whisper"]
    assert sides("it drops close to 30% today") == ["other"]
    assert sides("it drops close to 40% today") == ["unclear"]      # a third number
    assert sides("it drops close today") == ["unclear"]             # neither number
    assert sides("") == ["unclear"]                                 # heard nothing there: not a vote
    r = sc.trial([seg], checks, b, _words("it drops close to 30% today", 0.0, 0.5))["disputed"][0]
    assert "50%" in r["whisper"] and "30%" in r["other"] and r["third"] == "it drops close to 30% today"


def test_trial_negations_names_and_what_only_the_third_hears():
    seg = {"start": 0.0, "end": 3.0, "text": "we did something great now"}
    b = _words("we didn't get something great now", 0.0, 0.5)
    checks = sc.compare([seg], b)
    assert [r["sides"] for r in sc.trial([seg], checks, b, _words("we did not get something great now", 0.0, 0.4)
                                         )["disputed"]] == ["other"]
    assert [r["sides"] for r in sc.trial([seg], checks, b, _words("we did something great now", 0.0, 0.5)
                                         )["disputed"]] == ["whisper"]
    # a name: the third model's spelling variant of Whisper's name still counts for Whisper
    seg2 = {"start": 0.0, "end": 4.0, "text": "blah blah. The classic example is Steve Manos, he said."}
    b2 = _words("blah blah. The classic example is Steve Johnson, he said.", 0.0, 0.4)
    c2 = _words("blah blah. The classic example is Steve Manus, he said.", 0.0, 0.4)
    assert [r["sides"] for r in sc.trial([seg2], sc.compare([seg2], b2), b2, c2)["disputed"]] == ["whisper"]
    # the two agree and the third does not: listed apart, and only for segments the check did not mark
    segs = [seg, {"start": 3.0, "end": 6.0, "text": "a shortfall of 300 billion for 2030"}]
    b3 = b + _words("a shortfall of 300 billion for 2030", 3.0, 0.4)
    c3 = _words("we did something great now", 0.0, 0.5) + _words("a shortfall of 300 million for 2030", 3.0, 0.4)
    res = sc.trial(segs, sc.compare(segs, b3), b3, c3)
    assert [r["segment"] for r in res["disputed"]] == [0]
    assert [(r["segment"], "billion" in r["whisper"], "million" in r["third"]) for r in res["third_only"]] == [(1, True, True)]
    names = ("Whisper", "Parakeet", "Cohere")
    assert sc.trial_summary(res, names) == ("of 1 passage where Whisper and Parakeet disagree, Cohere agreed with "
                                            "Whisper in 1, with Parakeet in 0, and was unclear in 0; 1 passage more "
                                            "where only Cohere disagrees with Whisper")
    md = sc.trial_markdown("Lecture 9", res, [dict(name=n, model=n.lower(), words=5, seconds=s, version="1")
                                              for n, s in zip(names, (168.0, None, 20.5))], lambda i, after=False: f"00:0{i}")
    assert "### [00:00] Cohere agrees with Whisper" in md and '- [00:01] Whisper: "' in md
    assert "| seconds taken | 168.0 | not timed | 20.5 |" in md and "nothing in it comes from Cohere" in md


def test_trial_without_a_cross_check_lists_only_the_third_models_own_disagreements():
    seg = {"start": 0.0, "end": 3.0, "text": "it drops close to 50% today"}
    res = sc.trial([seg], {}, [], _words("it drops close to 30% today", 0.0, 0.5))
    assert res["disputed"] == [] and len(res["third_only"]) == 1
    assert sc.trial_summary(res, ("Whisper", "x", "Cohere")).startswith("no passages where Whisper and x disagree; 1 passage more")


def test_cohere_backend_calls_mlx_audio_and_flattens_words(monkeypatch, tmp_path):
    import importlib.util
    import sys
    import types
    calls = {}

    class WordAligner:
        def align(self, text, *args):
            raise ValueError("No feasible word boundary alignment for this transcript")
    original = WordAligner.align

    class Model:
        def generate(self, audio, **kw):
            calls.update(kw, audio=audio)
            lost = WordAligner().align("a chunk it cannot time")    # raises in mlx-audio: must not lose the rest
            return types.SimpleNamespace(segments=[
                {"start": -35.0, "end": 0.0, "text": "a chunk it cannot time", "words": lost},
                {"start": 0.0, "end": 35.0, "text": "a b", "words": [
                    {"word": " Fifty", "text": " Fifty", "start": 0.1, "end": 0.4},
                    {"word": "percent.", "text": "percent.", "start": 0.4, "end": 0.9}]},
                {"start": 35.0, "end": 40.0, "text": "", "words": []},
                {"start": 40.0, "end": 50.0, "text": "c", "words": [{"word": " ", "start": 40.0, "end": 40.1},
                                                                    {"word": "No", "start": 41.0, "end": 41.2}]}])

    def load(model_id):
        calls["model"] = model_id
        return Model()
    stt = types.ModuleType("mlx_audio.stt")
    stt.load = load
    monkeypatch.setitem(sys.modules, "mlx_audio", types.ModuleType("mlx_audio"))
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", stt)
    alignment = types.ModuleType("mlx_audio.stt.models.cohere_asr_v2.alignment")
    alignment.WordAligner = WordAligner
    for name in ("mlx_audio.stt.models", "mlx_audio.stt.models.cohere_asr_v2"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, alignment.__name__, alignment)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    cc = {"backend": "cohere", "model": "org/nano", "transcript_mode": "clean"}
    words, prov = sc.second_transcript(tmp_path / "a.wav", "el", cc)
    assert words == [{"start": 0.1, "end": 0.4, "word": "Fifty"}, {"start": 0.4, "end": 0.9, "word": "percent."},
                     {"start": 41.0, "end": 41.2, "word": "No"}]
    assert calls == {"model": "org/nano", "audio": str(tmp_path / "a.wav"), "language": "el",
                     "transcript_mode": "clean", "word_timestamps": True}
    assert prov["tool"] == "cohere" and prov["model"] == "org/nano" and prov["words"] == 3
    assert prov["chunks"] == 4 and prov["chunks_without_word_times"] == 1 and type(words) is list
    assert WordAligner.align is original                                   # mlx-audio is left as it was
    sc._cohere(tmp_path / "a.wav", None, {"model": "org/nano"})            # no language set: the model picks
    assert calls["language"] == "auto" and calls["transcript_mode"] == "verbatim"
    import pytest
    with pytest.raises(ValueError, match="does not cover the language 'tr'"):
        sc._cohere(tmp_path / "a.wav", "tr", cc)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)    # an mlx-audio before 0.6.10
    with pytest.raises(ImportError, match="mlx-audio 0.6.10 or later"):
        sc._cohere(tmp_path / "a.wav", "en", cc)


def _body(root):
    (md,) = (root / "sources").glob("*/source.md")
    text = md.read_text(encoding="utf-8")
    from knowlib.contract import read_frontmatter
    return read_frontmatter(md), text.split("\n---\n", 1)[1]


def test_trial_is_off_by_default_and_never_changes_the_lecture_text(tmp_path, monkeypatch):
    import shutil

    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required")
    from knowlib.config import DEFAULTS
    from knowlib.media import transcribe as tr
    from knowlib.runner import process

    from .fixtures import speechlike, write_wav
    assert DEFAULTS["transcription"]["trial"]["backend"] == "none"
    ran = []

    def whisper(wav, lang, prompt, tc):
        return [{"start": 0.0, "end": 3.0, "text": "It drops close to 50% today."},
                {"start": 3.0, "end": 6.0, "text": "A shortfall of 300 billion for 2030."}]

    def second(wav, lang, cc):
        ran.append(cc["model"])
        if cc["model"] == "broken":
            raise RuntimeError("no such model")
        a = "30%" if cc["model"] == "fake-parakeet" else "fifty percent"
        b = "billion" if cc["model"] == "fake-parakeet" else "million"
        return _words(f"It drops close to {a} today.", 0.0, 0.4) + _words(f"A shortfall of 300 {b} for 2030.", 3.0, 0.4)
    monkeypatch.setitem(tr.BACKENDS, "mlx-whisper", whisper)      # stand-ins, so the lines name Whisper and Parakeet
    monkeypatch.setitem(sc.BACKENDS, "parakeet", second)
    monkeypatch.setitem(sc.BACKENDS, "mock", second)
    base = "frame_selection: {backend: mock}\ntranscription:\n  backend: mlx-whisper\n  language: en\n" \
           "  cross_check: {backend: parakeet, model: fake-parakeet}\n"
    bodies = {}
    for name, extra in (("off", ""), ("on", "  trial: {backend: mock, model: fake-cohere}\n"),
                        ("broken", "  trial: {backend: mock, model: broken}\n")):
        root = tmp_path / name
        (root / "inbox").mkdir(parents=True)
        write_wav(root / "inbox" / "talk.wav", 0.6 * speechlike(8, seed=5))
        (root / "config.yaml").write_text(base + extra)
        rep = process(root)
        assert rep["failed"] == [], rep["failed"]
        fm, bodies[name] = _body(root)
        reports = list(root.rglob("speech_trial.md"))
        trial_flags = [f for f in fm["flags"] if f.startswith("speech trial")]
        if name == "off":
            assert ran == ["fake-parakeet"] and not reports and not trial_flags
            assert "**Speech check:**" in bodies["off"] and "30%" in bodies["off"]
        elif name == "on":
            assert ran[-1] == "fake-cohere" and len(reports) == 1 and len(trial_flags) == 1
            assert "Mock agreed with Whisper in 1, with Parakeet in 0" in trial_flags[0] and "1 passage more where only Mock" in trial_flags[0]
            assert str(reports[0].relative_to(root)) in trial_flags[0]
            md = reports[0].read_text(encoding="utf-8")
            assert "### [00:00] Mock agrees with Whisper" in md and "million" in md and "fake-cohere" in md
            assert "speech_trial" not in fm["pipeline"]
        else:
            assert not reports and trial_flags == ["speech trial unavailable: RuntimeError: no such model (transcription.trial)"]
    assert bodies["on"] == bodies["off"] == bodies["broken"]
    assert "million" not in bodies["on"] and "fifty percent" not in bodies["on"]


def test_ingest_marks_words_whisper_left_out_between_segments(tmp_path, monkeypatch):
    import shutil

    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required")
    from knowlib.media import transcribe as tr
    from knowlib.runner import process

    from .fixtures import speechlike, write_wav

    def whisper(wav, lang, prompt, tc):
        return [{"start": 0.0, "end": 3.0, "text": "It drops close to 50% today."},
                {"start": 5.0, "end": 8.0, "text": "A shortfall of 300 billion for 2030."}]

    def second(wav, lang, cc):
        return _words("It drops close to 50% today.", 0.0, 0.4) + _words("This is not a forecast.", 3.1, 0.35) + \
            _words("A shortfall of 300 billion for 2030.", 5.0, 0.4)
    monkeypatch.setitem(tr.BACKENDS, "mlx-whisper", whisper)      # stand-ins, so the lines name Whisper and Parakeet
    monkeypatch.setitem(sc.BACKENDS, "parakeet", second)
    monkeypatch.setitem(sc.BACKENDS, "mock", second)
    (tmp_path / "inbox").mkdir()
    write_wav(tmp_path / "inbox" / "talk.wav", 0.6 * speechlike(8, seed=5))
    (tmp_path / "config.yaml").write_text(
        "frame_selection: {backend: mock}\ntranscription:\n  backend: mlx-whisper\n  language: en\n"
        "  cross_check: {backend: parakeet, model: fake-parakeet}\n  trial: {backend: mock, model: fake-cohere}\n")
    rep = process(tmp_path)
    assert rep["failed"] == [], rep["failed"]
    fm, body = _body(tmp_path)
    assert '> [00:03] **Speech check:** Whisper left 2 seconds without text inside "…50% today. A shortfall of…"; ' \
           'Parakeet heard "…50% today. This is not a forecast. A shortfall of…". Words may be missing' in body
    checks = [f for f in fm["flags"] if f.startswith("speech check")]
    assert checks == ["speech check: 1 place where Whisper has no text and Parakeet heard words with a name, number or "
                      "negation: words may be missing from the transcript (marked 'Speech check' under Spoken)"]
    (report,) = tmp_path.rglob("speech_trial.md")
    md = report.read_text(encoding="utf-8")
    assert "### [00:03] Mock agrees with Parakeet (Whisper has no text for 2 seconds here: words may be missing)" in md
    assert '- Mock, in the same seconds: "It drops close to 50% today. This is not a forecast. A shortfall of 300 billion for 2030."' in md


def test_cohere_chunks_become_segments_the_size_of_whispers():
    from knowlib.media.transcribe import cohere_segments

    def ws(text, t0, step=0.5):
        out = []
        for k, w in enumerate(text.split()):
            out.append({"start": t0 + k * step, "end": t0 + k * step + 0.4, "word": w})
        return out
    words = ws("So we start. Hello.", 0.0) + ws("This is a long sentence that goes on and on, and on and on.", 2.5) + \
        ws("After a pause.", 12.0)
    chunks = [{"start": 0.0, "end": 35.0, "text": "x", "words": words},
              {"start": 35.0, "end": 70.0, "text": "a chunk it could not time", "words": []},
              {"start": 70.0, "end": 80.0, "text": "", "words": []}]
    segs = cohere_segments(chunks)
    texts = [s["text"] for s in segs]
    # "So we start." is under 4 seconds: it runs on into the next sentence; the pause before "After" cuts
    assert texts == ["So we start. Hello. This is a long sentence that goes on and on, and on and on.",
                     "After a pause.", "a chunk it could not time"]
    assert segs[0]["start"] == 0.0 and segs[0]["end"] == words[-4]["end"] and segs[1]["start"] == 12.0
    assert segs[2] == {"start": 35.0, "end": 70.0, "text": "a chunk it could not time"}
    assert segs[0]["words"][0] == {"start": 0.0, "end": 0.4, "word": "So"}
    long = ws(" ".join(["word"] * 80), 0.0, step=0.4)                 # 32 seconds, no punctuation, no pause
    cut = cohere_segments([{"start": 0, "end": 35, "text": "x", "words": long}])
    assert len(cut) == 2 and all(s["end"] - s["start"] <= 25 for s in cut)


def test_cohere_writes_the_transcript_without_a_glossary(monkeypatch, tmp_path):
    from knowlib.config import DEFAULTS
    from knowlib.media import speechcheck
    from knowlib.media import transcribe as tr
    assert DEFAULTS["transcription"]["backend"] == "cohere"
    got = {}

    def chunks(wav, lang, model_id, mode):
        got.update(lang=lang, model=model_id, mode=mode)
        return [{"start": 0.0, "end": 35.0, "text": "Before class.", "words": [
                    {"start": 1.0, "end": 1.5, "word": "Before"}, {"start": 1.5, "end": 2.0, "word": "class."}]},
                {"start": 35.0, "end": 70.0, "text": "The lecture.", "words": [
                    {"start": 40.0, "end": 40.5, "word": "The"}, {"start": 40.5, "end": 41.0, "word": "lecture."}]},
                {"start": 70.0, "end": 100.0, "text": "Untimed here.", "words": []}], 1
    monkeypatch.setattr(speechcheck, "cohere_chunks", chunks)
    monkeypatch.setattr(tr, "extract_wav", lambda audio, dest: dest)
    cfg = {"transcription": dict(DEFAULTS["transcription"], language="en", start_s=30)}
    segs, prov, flags = tr.transcribe(tmp_path / "a.m4a", tmp_path, cfg, language="en", glossary=["Little's Law"])
    assert [s["text"] for s in segs] == ["The lecture.", "Untimed here."]              # start_s drops the room
    assert got == {"lang": "en", "model": "mlx-community/cohere-transcribe-2.0-bf16", "mode": "clean"}
    assert prov["tool"] == "cohere" and prov["model"] == got["model"] and prov["transcript_mode"] == "clean"
    assert "glossary_terms" not in prov and prov["chunks_without_word_times"] == 1
    assert flags == ["transcription: Cohere could not time the words of 1 of its 3 chunks of about 35 seconds; "
                     "each is one segment over the chunk's seconds"]


def test_check_lines_name_the_model_that_wrote_the_transcript():
    c = {"whisper": "fifty percent", "other": "fifteen percent", "names": ["Cohere", "Parakeet"]}
    assert sc.check_line("14:51", c).startswith('> [14:51] **Speech check:** Cohere heard "fifty percent"; Parakeet heard')
    gap = dict(c, gap=2.0)
    assert sc.check_line("14:51", gap).startswith('> [14:51] **Speech check:** Cohere left 2 seconds without text')
    assert "Cohere" in privacy._NOT_NAMES
