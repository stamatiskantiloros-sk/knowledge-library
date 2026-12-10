"""Transcription, always local by default: Cohere Transcribe 2 (2B) through mlx-audio, on this Mac.

Language is set explicitly per session (no auto-detect on mixed Greek/English lectures). Cohere takes
no glossary; the Whisper backends (mlx-whisper, faster-whisper, whisper-cpp) seed their initial prompt
with the session glossary. Timestamps are in the primary audio's timeline; the caller maps them onto
the video timeline.

Cohere replaced Whisper large-v3-turbo as the default on 2026-12-10, after a trial on Operations
Management Lecture 5 (2 h 42 min): read passage by passage it got names and terms Whisper missed
("raw materials", "Carrefour", "lot for lot"), it never wrote the glossary prompt into the
transcript (Whisper did 55 times), and it took 317 seconds against Whisper's 1804.
"""
from __future__ import annotations

import gc
import json
import re
import shutil
import subprocess
from pathlib import Path

from ..contract import stage
from .av import extract_wav


def glossary_prompt(terms: list[str], max_chars: int) -> str | None:
    if not terms:
        return None
    out = "Glossary: "
    for t in terms:
        if len(out) + len(t) + 2 > max_chars:
            break
        out += t + ", "
    return out.rstrip(", ") + "."


NAMES = {"mlx-whisper": "Whisper", "faster-whisper": "Whisper", "whisper-cpp": "Whisper", "cohere": "Cohere",
         "subtitles": "Subtitles", "mock": "Mock"}


def transcriber_name(tc: dict) -> str:
    """What the lecture file calls the model that wrote the transcript ("Cohere heard …")."""
    return NAMES.get(tc["backend"], str(tc["backend"]).capitalize())


def transcriber_model(tc: dict) -> str:
    b = tc["backend"]
    return (tc.get("cohere_model") if b == "cohere" else tc.get("model") if b == "mlx-whisper" else
            tc.get("whisper_cpp_model") if b == "whisper-cpp" else
            tc.get("faster_whisper_model") if b == "faster-whisper" else b)


def whisper_language(lang: str | None, tc: dict) -> str | None:
    if lang in (None, "", "auto"):
        return None
    return tc.get("mixed_language_as", "el") if lang == "mixed" else lang


# ---- backends -----------------------------------------------------------------------------

class _GlossaryEveryWindow:
    """Keep the glossary prompt on every 30-second window. Whisper uses initial_prompt only until it
    resets the context, and with condition_on_previous_text false (which stops hallucination loops
    running on) it resets after the first window: the glossary would help the first 30 seconds of a
    lecture only. This prepends it to each window's prompt while it is active."""

    def __init__(self, prompt: str | None, lang: str | None):
        self.prompt, self.lang, self.tokens, self.orig = prompt, lang, None, None

    def __enter__(self):
        if not self.prompt:
            return self
        from dataclasses import replace
        from mlx_whisper import whisper as W
        from mlx_whisper.tokenizer import get_tokenizer
        self.orig = W.Whisper.decode
        outer = self

        def decode(model, mel, options, *args, **kw):
            if outer.tokens is None:
                tok = get_tokenizer(model.is_multilingual, num_languages=model.num_languages,
                                    language=outer.lang, task="transcribe")
                outer.tokens = tok.encode(" " + outer.prompt.strip())
            p = options.prompt
            if p is None or (isinstance(p, list) and p[:len(outer.tokens)] != outer.tokens):
                options = replace(options, prompt=outer.tokens + list(p or []))
            return outer.orig(model, mel, options, *args, **kw)

        W.Whisper.decode = decode
        return self

    def __exit__(self, *exc):
        if self.orig is not None:
            from mlx_whisper import whisper as W
            W.Whisper.decode = self.orig


def _mlx_whisper(wav: Path, lang, prompt, tc: dict) -> list[dict]:
    import mlx_whisper
    extra = {}
    if tc.get("start_s"):                              # skip what comes before the lecture
        extra["clip_timestamps"] = str(float(tc["start_s"]))
    if tc.get("hallucination_silence_s") and tc.get("word_timestamps", True):
        extra["hallucination_silence_threshold"] = float(tc["hallucination_silence_s"])
    carry = prompt if tc.get("glossary_every_window", True) else None
    with _GlossaryEveryWindow(carry, lang):
        r = mlx_whisper.transcribe(str(wav), path_or_hf_repo=tc["model"], language=lang,
                                   initial_prompt=prompt, word_timestamps=tc.get("word_timestamps", True),
                                   condition_on_previous_text=tc.get("condition_on_previous_text", False),
                                   verbose=None, **extra)
    return [_seg(s) for s in r["segments"]]


def _faster_whisper(wav: Path, lang, prompt, tc: dict) -> list[dict]:
    from faster_whisper import WhisperModel
    model = WhisperModel(tc.get("faster_whisper_model", "large-v3-turbo"), device="auto", compute_type="auto")
    extra = {"clip_timestamps": str(float(tc["start_s"]))} if tc.get("start_s") else {}
    segs, _ = model.transcribe(str(wav), language=lang, initial_prompt=prompt, vad_filter=True, **extra,
                               word_timestamps=tc.get("word_timestamps", True),
                               condition_on_previous_text=tc.get("condition_on_previous_text", False))
    out = []
    for s in segs:
        out.append({"start": s.start, "end": s.end, "text": s.text.strip(),
                    "words": [{"start": w.start, "end": w.end, "word": w.word} for w in (s.words or [])]})
    return out


def _whisper_cpp(wav: Path, lang, prompt, tc: dict) -> list[dict]:
    exe = shutil.which("whisper-cli") or shutil.which("whisper-cpp")
    if not exe:
        raise RuntimeError("whisper-cli not found (brew install whisper-cpp)")
    model = str(Path(tc["whisper_cpp_model"]).expanduser())
    base = wav.with_suffix("")
    cmd = [exe, "-m", model, "-f", str(wav), "-ojf", "-of", str(base), "-l", lang or "auto"]
    if prompt:
        cmd += ["--prompt", prompt]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    data = json.loads(Path(f"{base}.json").read_text(encoding="utf-8"))
    return [{"start": t["offsets"]["from"] / 1000, "end": t["offsets"]["to"] / 1000,
             "text": t["text"].strip()} for t in data.get("transcription", [])]


_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


class _Segments(list):
    """A backend's segments, with what it wants recorded in the provenance and flags."""
    notes: dict = {}


_END = re.compile(r"[.?!…][\"')\]]*$")


def cohere_segments(chunks: list[dict], *, pause_s: float = 1.5, sentence_s: float = 4.0, comma_s: float = 12.0,
                    most_s: float = 25.0) -> list[dict]:
    """Cohere's chunks of about 35 seconds cut into segments the size of Whisper's, by its word times:
    after the end of a sentence once a segment is 4 seconds long, after a comma once it is 12, before a
    pause of 1.5 seconds, and before a word that would take it past 25. A chunk Cohere could not time
    stays one segment over the chunk's seconds."""
    out: list[dict] = []

    def flush(cur: list[dict]) -> None:
        if cur:
            out.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": " ".join(w["word"] for w in cur),
                        "words": [dict(w) for w in cur]})
            cur.clear()
    for c in chunks:
        if not c.get("text"):
            continue
        if not c.get("words"):
            out.append({"start": c["start"], "end": c["end"], "text": c["text"]})
            continue
        cur: list[dict] = []
        for w in c["words"]:
            if cur and (w["start"] - cur[-1]["end"] >= pause_s or w["end"] - cur[0]["start"] > most_s):
                flush(cur)
            cur.append(w)
            took = w["end"] - cur[0]["start"]
            if (_END.search(w["word"]) and took >= sentence_s) or (w["word"].endswith(",") and took >= comma_s):
                flush(cur)
        flush(cur)
    return out


def _cohere(wav: Path, lang, prompt, tc: dict) -> list[dict]:
    from .speechcheck import cohere_chunks
    chunks, untimed = cohere_chunks(wav, lang, tc["cohere_model"], tc.get("transcript_mode", "clean"))
    start = float(tc.get("start_s") or 0)                 # skip what comes before the lecture
    segs = _Segments(x for x in cohere_segments(chunks) if x["start"] >= start)
    segs.notes = {"chunks": len(chunks), "chunks_without_word_times": untimed or None}
    return segs


def _ts(s: str) -> float:
    m = _TS.search(s)
    h, mi, se, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(se) + int(ms.ljust(3, "0")) / 1000


def parse_subtitles(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    out = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [ln for ln in block.strip().splitlines() if ln.strip()]
        idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if idx is None:
            continue
        a, b = lines[idx].split("-->")
        body_lines = lines[idx + 1:]
        # some exporters (e.g. Udemy downloads) put the cue number after the text as well
        while body_lines and body_lines[-1].strip().isdigit():
            body_lines.pop()
        body = " ".join(re.sub(r"<[^>]+>", "", ln) for ln in body_lines).strip()
        if body:
            out.append({"start": _ts(a), "end": _ts(b), "text": body})
    return out


def _mock(wav: Path, lang, prompt, tc: dict) -> list[dict]:
    from .av import load_wav
    x, sr = load_wav(wav)
    dur = len(x) / sr
    return [{"start": float(t), "end": float(min(t + 10, dur)), "text": f"[mock speech {int(t)}s]"}
            for t in range(0, int(dur), 10)]


def _seg(s: dict) -> dict:
    out = {"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()}
    if s.get("words"):
        out["words"] = [{"start": w["start"], "end": w["end"], "word": w["word"]} for w in s["words"]]
    return out


BACKENDS = {"mlx-whisper": _mlx_whisper, "faster-whisper": _faster_whisper,
            "whisper-cpp": _whisper_cpp, "cohere": _cohere, "mock": _mock}
PACKAGES = {"mlx-whisper": "mlx-whisper", "faster-whisper": "faster-whisper", "cohere": "mlx-audio"}


def clean_repetitions(segs: list[dict]) -> tuple[list[dict], int]:
    """A model can loop on silence (Whisper does); collapse 3+ identical consecutive segments."""
    out, dropped, run = [], 0, 0
    for s in segs:
        if out and s["text"] and s["text"] == out[-1]["text"]:
            run += 1
            if run >= 2:
                out[-1]["end"] = s["end"]
                dropped += 1
                continue
        else:
            run = 0
        out.append(s)
    return [s for s in out if s["text"]], dropped


def transcribe(audio: Path, work: Path, cfg: dict, *, language: str | None, glossary: list[str],
               subtitles: list[Path] | None = None) -> tuple[list[dict], dict, list[str]]:
    tc = cfg["transcription"]
    backend = tc["backend"]
    flags: list[str] = []
    if subtitles and backend == "subtitles" or (subtitles and tc.get("prefer_subtitles")):
        segs = parse_subtitles(subtitles[0])
        return segs, {"tool": "subtitles", "file": subtitles[0].name}, flags
    if backend == "subtitles":
        raise RuntimeError("transcription.backend is 'subtitles' but the session has no .srt/.vtt")
    wav = extract_wav(audio, work / "transcribe.wav")
    lang = whisper_language(language, tc)
    prompt = None if backend == "cohere" else glossary_prompt(glossary, int(tc.get("glossary_prompt_chars", 800)))
    segs = BACKENDS[backend](wav, lang, prompt, tc)
    notes = getattr(segs, "notes", {})
    gc.collect()
    if n := notes.get("chunks_without_word_times"):
        flags.append(f"transcription: {transcriber_name(tc)} could not time the words of {n} of its "
                     f"{notes['chunks']} chunks of about 35 seconds; each is one segment over the chunk's seconds")
    segs, dropped = clean_repetitions(segs)
    if dropped:
        flags.append(f"transcription: collapsed {dropped} repeated segments (possible hallucination loop)")
    prov = stage(backend, model=transcriber_model(tc), package=PACKAGES.get(backend), language=lang,
                 glossary_terms=(len(glossary) or None) if prompt else None,
                 transcript_mode=tc.get("transcript_mode", "clean") if backend == "cohere" else None,
                 start_s=tc.get("start_s") or None, **notes)
    return segs, prov, flags


def map_segments(segs: list[dict], fn) -> list[dict]:
    out = []
    for s in segs:
        m = dict(s, start=fn(s["start"]), end=fn(s["end"]))
        if "words" in s:
            m["words"] = [dict(w, start=fn(w["start"]), end=fn(w["end"])) for w in s["words"]]
        out.append(m)
    return out
