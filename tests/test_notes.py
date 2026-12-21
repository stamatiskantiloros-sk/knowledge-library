"""knowlib check-notes on a hand-built library: each check catches its planted problem and passes good notes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from knowlib.notecheck import Source, claim_numbers, key, run

BOOK = """---
title: Finance Book
---
<!-- page 52 (pdf 68) -->
Beta measures market risk. The market premium is 5.5% over 1,000 firms.

<!-- page 53 (pdf 69) -->
"The cost of capital is the rate of return investors require." WACC was 8.5% for Disney.

<!-- page 54 (pdf 70) -->
Unlevered beta is 0.9 for the sector.
"""

LECTURE = """---
title: Lecture 4
---
# Lecture 4

## Slide 1 (00:00–01:30)

**On slide:** WACC = E/V × Re + D/V × Rd × (1 − T)

## Slide 2 (01:30–03:00)

**On slide:** Example: WACC of 8.5% with a tax rate of 25%.
"""

DECK = """---
title: Deck
---
## Slide 1: Capital structure

Debt ratio of 40% is the target. WACC falls as debt rises, then climbs again.
WACC and capital structure, WACC and taxes, WACC again.
"""


def note(slug: str, title: str, body: str, sources: list[str], aliases=(), updated="2026-11-06") -> str:
    meta = {"title": title, "aliases": list(aliases), "sources": sources, "updated": updated}
    return "---\n" + json.dumps(meta) + "\n---\n# " + title + "\n\nSummary.\n\n" + body


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "lib"
    for sid, text in (("book", BOOK), ("lecture-4", LECTURE), ("deck", DECK)):
        (root / "sources" / sid).mkdir(parents=True)
        (root / "sources" / sid / "source.md").write_text(text)
    (root / "notes").mkdir()
    entries = {sid: {"source_id": sid, "status": "done", "synthesized": sid != "deck", "updated_at": "2026-11-01T10:00:00"}
               for sid in ("book", "lecture-4", "deck")}
    (root / "manifest.json").write_text(json.dumps({"version": 1, "entries": entries}))
    (root / "index.md").write_text("# Index\n\n- [[wacc]]\n- [[cost-of-capital]]\n<!-- - [[example]] -->\n")
    return root


def write(root: Path, slug: str, text: str) -> None:
    (root / "notes" / f"{slug}.md").write_text(text)


def messages(findings, check, level=None):
    return [f.message for f in findings if f.check == check and (level is None or f.level == level)]


def test_number_matching():
    assert {8.5, 1000.0} <= claim_numbers("WACC of 8.50% across 1,000 firms")
    assert 0.6 in claim_numbers("beta 0,6")                     # decimal comma
    assert 7.0 not in claim_numbers("step 7")                   # small counts are not checked
    assert key("Net Present Values") == key("net present value")


def test_locators():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for sid, text in (("book", BOOK), ("lecture", LECTURE)):
            (Path(d) / sid).mkdir()
            (Path(d) / sid / "source.md").write_text(text)
        book, lecture = Source(Path(d) / "book"), Source(Path(d) / "lecture")
        assert "Disney" in book.region("p. 53")[0] and "0.9" in book.region("pp. 53–54")[0]
        assert book.region("p. 99")[1] == "has no page 99"
        assert "tax rate" in lecture.region("slide 2, 02:10")[0]
        assert "runs 01:30–03:00" in lecture.region("slide 2, 05:00")[1]
        assert "tax rate" in lecture.region("02:00")[0]
        assert "not a page" in lecture.region("chapter 3")[1]


def test_good_notes_pass(library):
    write(library, "wacc", note("wacc", "Weighted average cost of capital",
        "## Key points\n- Disney's WACC was 8.5% [@book, p. 53].\n"
        "- The formula is E/V × Re + D/V × Rd × (1 − T) [@lecture-4, slide 1, 00:40].\n"
        "- The deck targets a debt ratio of 40% [@deck, § Capital structure].\n\n## Related\n- [[cost-of-capital]]\n",
        ["book", "lecture-4", "deck"], aliases=["WACC"]))
    write(library, "cost-of-capital", note("cost-of-capital", "Cost of capital",
        '## Key points\n- "The cost of capital is the rate of return investors require." [@book, p. 53]\n',
        ["book"]))
    findings = run(library)
    assert [f for f in findings if f.level in ("error", "warning")] == [], findings


def test_citation_problems(library):
    write(library, "wacc", note("wacc", "WACC",
        "## Key points\n- The premium is 6.5% [@book, p. 52].\n"            # wrong number
        "- Unlevered beta is 0.9 [@book, p. 53].\n"                         # one page off
        "- Slide 9 shows it [@lecture-4, slide 9].\n"                       # no such slide
        "- Ghost source [@nowhere, p. 1].\n"                                # no such source
        "- WACC rises with leverage beyond the optimum.\n",                 # no citation
        ["book", "lecture-4"]))
    found = messages(run(library, only=["citations"]), "citations")
    assert any("does not contain 6.5" in m for m in found)
    assert any("does not contain 0.9; it is on p. 54" in m for m in found)
    assert any("has no slide 9" in m for m in found)
    assert any("[@nowhere] is not a source" in m for m in found)
    assert any(m.startswith("no citation") for m in found)


def test_duplicates(library):
    write(library, "wacc", note("wacc", "Weighted average cost of capital",
        "## Key points\n- Disney's WACC was 8.5% for the year and the firm kept it [@book, p. 53].\n", ["book"],
        aliases=["WACC"]))
    write(library, "weighted-average-cost-of-capital", note("weighted-average-cost-of-capital", "WACC",
        "## Key points\n- Disney's WACC was 8.5% for the year and the firm kept it [@book, p. 53].\n", ["book"]))
    found = run(library, only=["duplicates"])
    assert any("both are called" in m for m in messages(found, "duplicates", "warning"))
    assert any("same claim as in" in m for m in messages(found, "duplicates", "info"))


def test_consolidation(library):
    write(library, "wacc", note("wacc", "WACC",
        "## Key points\n- Disney's WACC was 8.5% [@book, p. 53].\n\n## Related\n- [[capm]]\n",
        ["book", "lecture-4"], updated="2026-10-30"))
    found = messages(run(library, only=["consolidation"]), "consolidation")
    assert any("listed in sources but never cited: lecture-4" in m for m in found)
    assert any("[[capm]] has no note" in m for m in found)
    assert any("[[cost-of-capital]] has no note" in m for m in found)       # index points to a missing note
    assert not any("[[example]]" in m for m in found)                       # commented-out example ignored
    assert any("lecture-4 is marked synthesized but no note cites it" in m for m in found)
    assert any("book was reprocessed on 2026-11-01, after this note" in m for m in found)
    assert any("also discussed in, not cited: deck (wacc " in m for m in found)  # names the matching term


def test_review_round_trip_through_the_session(library):
    from knowlib import notereview
    from knowlib.providers.agent import AgentJobsWaiting
    write(library, "wacc", note("wacc", "WACC",
        "## Key points\n- Disney's WACC was 8.5% [@book, p. 53].\n"
        "- WACC is always the right discount rate for every project [@book, p. 53].\n"
        "- Beta measures market risk [@book, p. 52].\n", ["book"]))
    session = {"notes_review": {"backend": "agent", "agent_model": "sonnet"}}
    with pytest.raises(AgentJobsWaiting):
        notereview.run(library, overrides=session)
    jobs = json.loads((library / ".work" / "agent" / "jobs.json").read_text())
    assert len(jobs) == 1 and jobs[0]["model"] == "sonnet"
    prompt = jobs[0]["prompt"]
    assert prompt.count("[P1] book, p. 53") == 1 and "[P2] book, p. 52" in prompt   # each passage sent once
    assert "Disney" in prompt and "3. Beta measures market risk" in prompt
    Path(jobs[0]["answer"]).write_text(json.dumps({"claims": [
        {"n": 1, "verdict": "supported", "reason": "'WACC was 8.5% for Disney'"},
        {"n": 2, "verdict": "unsupported", "reason": "the passage says nothing about every project"},
        {"n": 3, "verdict": "partly", "reason": "'measures market risk' but nothing more"}]}))
    found = notereview.run(library, overrides=session)
    assert [f.level for f in found] == ["error", "warning"]
    assert "unsupported: WACC is always" in found[0].message and "every project" in found[0].message
    assert notereview.run(library, overrides=session) == found  # cached: no new jobs


def test_review_keeps_local_only_sources_on_the_machine(library):
    from knowlib import notereview
    from knowlib.providers.base import LocalOnlyViolation
    m = json.loads((library / "manifest.json").read_text())
    m["entries"]["book"]["local_only"] = True
    (library / "manifest.json").write_text(json.dumps(m))
    write(library, "wacc", note("wacc", "WACC", "## Key points\n- Disney's WACC was 8.5% [@book, p. 53].\n", ["book"]))
    session = {"notes_review": {"backend": "agent", "agent_model": "sonnet"}}
    found = notereview.run(library, overrides=session)          # nothing to send, so no job and no wait
    assert len(found) == 1 and "not reviewed: cites local_only book" in found[0].message
    with pytest.raises(LocalOnlyViolation):
        notereview.run(library, overrides={"local_only": True, **session})


def test_local_only_sticks_in_the_manifest(tmp_path):
    from knowlib.manifest import Manifest
    m = Manifest(tmp_path / "manifest.json")
    m.record_success("a.pdf", content_hash="h", source_id="a", ingestor="pdf", pipeline={}, flags=[], local_only=True)
    m.record_success("a.pdf", content_hash="h2", source_id="a", ingestor="pdf", pipeline={}, flags=[])
    assert m.entries["a.pdf"]["local_only"] is True


def test_reviewer_is_configured_like_any_model():
    from knowlib.config import DEFAULTS, deep_merge
    from knowlib.notereview import reviewer_section
    cfg = deep_merge(DEFAULTS, {"frame_selection": {"backend": "openai", "openai_model": "fast",
                                                    "caption_model": {"openai_model": "strong", "context_length": 16384}}})
    s = reviewer_section(cfg)
    assert s["openai_model"] == "strong" and s["backend"] == "openai"           # default: the strong local model
    s = reviewer_section(deep_merge(cfg, {"notes_review": {"openai_model": "other-family", "context_length": 32768}}))
    assert (s["openai_model"], s["context_length"]) == ("other-family", 32768)  # notes_review wins
    s = reviewer_section(deep_merge(cfg, {"notes_review": {"backend": "agent", "agent_model": "sonnet"}}))
    assert (s["backend"], s["agent_model"]) == ("agent", "sonnet")


def test_a_slide_runs_past_the_headings_of_its_own_text(tmp_path):
    md = tmp_path / "lecture.md"
    md.write_text("---\nid: x\n---\n# Lecture\n\n## Slide 7 (39:03–1:13:55)\n**On slide:**\n\n## Three Core Decisions\n"
                  "- Investment\n\n**Spoken:**\n\n[48:38] Out of 10 decision, 8, 7 has to do with money.\n\n"
                  "## Slide 8 (1:13:55–1:47:01)\n**Spoken:**\n[1:14:00] Next.\n\n## Page renders\nnothing\n")
    src = Source(md, "x")
    text, problem = src.region("slide 7, 48:38")
    assert not problem and "8, 7 has to do with money" in text and "Next." not in text
    assert "nothing" not in src.region("slide 8")[0]


def test_a_formula_block_cited_on_its_last_line_is_one_claim():
    from knowlib.notecheck import Note, claims
    body = ("## Key points\nThe cash conversion cycle is the time from paying for inventory to collecting cash [@b, p. 1].\n"
            "$$CCC = AR + INV - AP$$\nwhere\n$$AR = \\\\frac{A}{S}$$ [@b, p. 2].\n\n$$X = 1$$\n")
    note = Note.__new__(Note)
    note.body = body
    got = claims(note)
    assert len(got) == 2 and got[0][1].endswith("[@b, p. 2].") and got[1][1] == "$$X = 1$$"


def test_negative_numbers_and_currency_prefixes_match_how_books_print_them():
    from knowlib.notecheck import present
    assert present({-3353.0}, "Net working capital = 10,890 - 14,243 = - $3,353") == {-3353.0}
    assert present({-4000.0, 2.53}, "NPV = − 4,000 + ... NPV at 10% of $A2.53 billion") == {-4000.0, 2.53}
    assert present({3353.0}, "- $3,353") == {3353.0} and present({12.0}, "no such number") == set()


def test_a_slide_cited_at_a_time_gives_the_slide_and_the_passage_at_that_time(tmp_path):
    md = tmp_path / "lecture.md"
    speech = "".join(f"[{m}:00] passage {m}.\n\n" for m in range(10, 40))
    md.write_text("---\nid: x\n---\n## Slide 8 (10:00–39:59)\n**On slide:** Goal of financial management\n\n"
                  "**Spoken:**\n\n" + speech + "## Slide 9 (40:00–41:00)\n")
    text, problem = Source(md, "x").region("slide 8, 30:00")
    assert not problem and "Goal of financial management" in text
    assert "passage 30." in text and "passage 31." in text
    assert "passage 29." not in text and "passage 32." not in text
    assert "passage 12." in Source(md, "x").region("slide 8")[0]


def test_latex_thousands_and_quotes_closing_on_punctuation():
    from knowlib.notecheck import number_values
    assert number_values(r"$167{,}664 and 83{,}832") == {167664.0, 83832.0}


TALK = """---
title: Lecture 2
---
# Lecture 2

## Slide 1 (00:00–02:00) · Part A
![Slide 1](assets/f1.jpg) · [full resolution](assets/f1.jpg)
> **OCR check:** the vision model's text and classic OCR disagree

**On slide:**

Escondido Power Plant: PPA rate 28 $/MWh

**OCR text (apple-vision):**

Chrome File Edit View

**Spoken:**

[00:10] In general the plant earns 28 dollars per megawatt hour, but not when it is down.
[01:20] A student team presented Nvidia.

## Slide 2 (02:00–04:00) · Part A

**On slide:**

Working capital

**Spoken:**

[02:30] Working capital is the money tied up in receivables and inventory.

## Dropped frames

- 05:00: nothing
"""

SHEET = """---
title: Exhibits
---
# Exhibits

## Contents

- Exhibit 1

## Exhibit 1

| Year | Output |
|---|---|
| 2001 | 4380 |

## Loan

| Rate | 7% |
"""


def test_write_notes_cuts_whole_sources_into_citable_places(tmp_path):
    from knowlib.writenotes import parse_plan, pick_units, source_units, unit_text
    keys, themes = parse_plan("- BR = brealey-1a\n\n## A. Lecture 2\nSources: lecture-2, exhibits\n"
                              "- escondido — the case\n\n## B. Books\nChapters: BR 5\n- npv — NPV\n")
    assert themes[0]["sources"] == ["lecture-2", "exhibits"] and themes[0]["chapters"] == []
    assert themes[1]["sources"] == [] and themes[1]["chapters"] == [("BR", 5, None)]
    for sid, text in (("lecture-2", TALK), ("exhibits", SHEET)):
        (tmp_path / sid).mkdir()
        (tmp_path / sid / "source.md").write_text(text)
    talk, sheet = Source(tmp_path / "lecture-2"), Source(tmp_path / "exhibits")
    units = source_units(talk)
    assert [u["loc"] for u in units] == ["slide 1, 00:00–02:00", "slide 2, 02:00–04:00"]
    assert "28 $/MWh" in units[0]["text"] and "[00:10] In general" in units[0]["text"]
    assert "Chrome File" not in units[0]["text"] and "OCR check" not in units[0]["text"]   # screen noise left out
    assert "Escondido" in units[0]["preview"] and "In general the plant" in units[0]["preview"]
    assert [u["loc"] for u in source_units(sheet)] == ["§ Exhibit 1", "§ Loan"]           # no Contents
    assert pick_units(units, ["slide 1-2"]) == [0, 1] and pick_units(source_units(sheet), ["§ loan"]) == [1]
    text = unit_text(talk, units, [1], 10_000)
    assert text.startswith("[@lecture-2, slide 2, 02:00–04:00]\n## Slide 2") and "receivables" in text
    # a slide with a long stretch of speech comes in parts, each with its times, so its later teaching can be picked
    from knowlib import writenotes
    long_talk = TALK.replace("[02:30] Working capital is the money tied up in receivables and inventory.",
                             "\n".join(f"[{2 + k // 60:02d}:{k % 60:02d}] " + ("Working capital is cash tied up. " if k == 50 else "Filler words. ") * 20
                                        for k in range(0, 60, 5)))
    (tmp_path / "long").mkdir()
    (tmp_path / "long" / "source.md").write_text(long_talk)
    monkey = writenotes.SPEECH_PART
    writenotes.SPEECH_PART = 1000
    try:
        parts = writenotes.source_units(Source(tmp_path / "long"))
    finally:
        writenotes.SPEECH_PART = monkey
    later = [u for u in parts if u["slide"] == 2]
    assert len(later) > 2 and later[0]["header"] == "slide 2, 02:00–02:10" and "**On slide:**" in later[0]["text"]
    assert later[1]["text"].startswith("## Slide 2 (continued)") and "On slide" not in later[1]["text"]
    assert any("Working capital is cash tied up" in u["text"] for u in later[1:]) and later[1]["preview"].startswith("Filler")
    assert pick_units(parts, ["slide 2"]) == [i for i, u in enumerate(parts) if u["slide"] == 2]
    assert pick_units(parts, [later[1]["header"]]) == [parts.index(later[1])]
    for loc in ("slide 1, 00:10", "slide 2, 02:30"):                  # what the prompt asks for, check-notes reads
        assert talk.region(loc)[1] == ""
    assert sheet.region("§ Loan")[1] == ""


def test_write_notes_writes_a_note_from_a_lecture(library, monkeypatch):
    from knowlib import writenotes
    (library / "sources" / "lecture-2").mkdir()
    (library / "sources" / "lecture-2" / "source.md").write_text(TALK)
    m = json.loads((library / "manifest.json").read_text())
    m["entries"]["lecture-2"] = {"source_id": "lecture-2", "status": "done", "updated_at": "2026-11-01T10:00:00"}
    (library / "manifest.json").write_text(json.dumps(m))
    plan = library / "notes" / "_plan.md"
    plan.write_text("## A. Lecture 2\nSources: lecture-2\n- working-capital — working capital in the lecture\n")
    prompts = []

    class Fake:
        model, is_local, last_finish = "fake", False, "stop"

        def generate(self, images, prompt, **kw):
            prompts.append(prompt)
            if prompt.startswith("You are planning"):
                return '{"parts": {"lecture-2": ["slide 2"]}}'
            return ("---\ntitle: Working capital\naliases: []\nsources: [lecture-2]\nupdated: 2026-11-20\n---\n"
                    "# Working capital\n\nSummary [@lecture-2, slide 2, 02:30].\n\n## Key points\n"
                    "- Working capital is the money tied up in receivables and inventory [@lecture-2, slide 2, 02:30].\n")

        def close(self):
            pass
    monkeypatch.setattr(writenotes, "get_vision_provider", lambda section, cfg: Fake())
    done = writenotes.run(library, plan, themes_wanted=[], notes_wanted=[], writer={"backend": "fake"}, force=False)
    assert done == ["working-capital"]
    assert "Material:\n[@lecture-2, slide 1, 00:00–02:00]" in prompts[0]      # small: every slide, no picking
    assert "never \"not X\"" in prompts[0] and "a student presentation" in prompts[0]
    assert 'Call the speaker "the lecturer"' in prompts[0]
    assert "receivables" in (library / "notes" / "working-capital.md").read_text()
    # too big to send whole: the model picks from the list of slides, and only those are sent;
    # the speaker is called what the library's handbook calls them
    prompts.clear()
    done = writenotes.run(library, plan, themes_wanted=[], notes_wanted=[], force=True,
                          writer={"backend": "fake", "max_prompt_chars": 400},
                          overrides={"handbook": {"speaker": "the professor"}})
    assert done == ["working-capital"] and prompts[0].startswith("You are planning")
    assert "- slide 1, 00:00–02:00: Escondido" in prompts[0]
    assert "[@lecture-2, slide 2, 02:00–04:00]" in prompts[1] and "slide 1, 00:00" not in prompts[1]
    assert 'Call the speaker "the professor"' in prompts[1] and "lecturer" not in prompts[1].split("Material:")[0]



def test_write_notes_keeps_the_draft_when_the_revision_is_not_a_note(library, monkeypatch):
    """A model that finds nothing to fix may answer with an explanation: that must not replace the note."""
    from knowlib import writenotes
    (library / "sources" / "lecture-2").mkdir()
    (library / "sources" / "lecture-2" / "source.md").write_text(TALK)
    m = json.loads((library / "manifest.json").read_text())
    m["entries"]["lecture-2"] = {"source_id": "lecture-2", "status": "done", "updated_at": "2026-11-01T10:00:00"}
    (library / "manifest.json").write_text(json.dumps(m))
    plan = library / "notes" / "_plan.md"
    plan.write_text("## A. Lecture 2\nSources: lecture-2\n- working-capital — working capital in the lecture\n")
    draft = ("---\ntitle: Working capital\naliases: []\nsources: [lecture-2]\nupdated: 2026-11-20\n---\n"
             "# Working capital\n\nSummary [@lecture-2, slide 2, 02:30].\n\n## Key points\n"
             "- Receivables and inventory tie up money [@lecture-2, slide 9, 02:30].\n")

    class Fake:
        model, is_local, last_finish = "fake", False, "stop"

        def generate(self, images, prompt, **kw):
            if prompt.startswith("Below is a topic note"):
                return "I checked the flagged citation and it is correct, so there is nothing to change."
            return draft

        def close(self):
            pass
    monkeypatch.setattr(writenotes, "get_vision_provider", lambda section, cfg: Fake())
    done = writenotes.run(library, plan, themes_wanted=[], notes_wanted=[], writer={"backend": "fake"}, force=False)
    assert done == ["working-capital"]
    assert (library / "notes" / "working-capital.md").read_text() == draft


class FakeWriter:
    """Stands in for the writer: records the prompt and returns a fixed revision."""
    backend, model, is_local, last_finish = "fake", "fake-writer", True, "stop"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate(self, images, prompt, **kw):
        self.prompts.append(prompt)
        return self.reply

    def close(self):
        pass


def test_revise_sends_the_flags_to_the_writer_and_keeps_only_a_sound_revision(library, monkeypatch):
    from knowlib import noterevise, notereview
    from knowlib.providers.agent import AgentJobsWaiting
    from knowlib.providers import get_vision_provider as real
    body = ("## Key points\n- Disney's WACC was 8.5% [@book, p. 53].\n"
            "- WACC is always the right discount rate for every project [@book, p. 53].\n"
            "- Beta measures market risk and nothing else [@book, p. 52].\n")
    write(library, "wacc", note("wacc", "WACC", body, ["book"]))
    session = {"notes_review": {"backend": "agent", "agent_model": "sonnet"}}
    with pytest.raises(AgentJobsWaiting):
        notereview.run(library, overrides=session)
    job = json.loads((library / ".work" / "agent" / "jobs.json").read_text())[0]
    Path(job["answer"]).write_text(json.dumps({"claims": [
        {"n": 1, "verdict": "supported", "reason": "ok"},
        {"n": 2, "verdict": "unsupported", "reason": "nothing about every project"},
        {"n": 3, "verdict": "partly", "reason": "'measures market risk', not 'nothing else'"}]}))
    notereview.run(library, overrides=session)
    before = (library / "notes" / "wacc.md").read_text()
    good = before.replace("- WACC is always the right discount rate for every project [@book, p. 53].\n", "") \
                 .replace("market risk and nothing else", "market risk")
    fake = FakeWriter(good)
    monkeypatch.setattr(noterevise, "get_vision_provider",
                        lambda sec, cfg: fake if sec.get("backend") == "fake" else real(sec, cfg))
    assert noterevise.run(library, writer={"backend": "fake"}, overrides=session) == ["wacc"]
    sent = fake.prompts[0]
    assert "2. unsupported: WACC is always" in sent and "nothing about every project" in sent
    assert "[P1] book, p. 53" in sent and "1. supported" not in sent        # only the flagged claims
    after = (library / "notes" / "wacc.md").read_text()
    assert "every project" not in after and "nothing else" not in after and "8.5%" in after
    assert "revised by fake-writer" in (library / "notes" / "_synthesis-log.md").read_text()
    # the revised note is a new prompt for the reviewer: no cached verdicts, so nothing more to revise
    assert noterevise.run(library, writer={"backend": "fake"}, overrides=session) == []


def test_revise_refuses_a_revision_that_breaks_the_note(library, monkeypatch):
    from knowlib import noterevise, notereview
    from knowlib.providers.agent import AgentJobsWaiting
    from knowlib.providers import get_vision_provider as real
    write(library, "wacc", note("wacc", "WACC", "## Key points\n- Beta measures market risk and more [@book, p. 52].\n", ["book"]))
    session = {"notes_review": {"backend": "agent", "agent_model": "sonnet"}}
    with pytest.raises(AgentJobsWaiting):
        notereview.run(library, overrides=session)
    job = json.loads((library / ".work" / "agent" / "jobs.json").read_text())[0]
    Path(job["answer"]).write_text(json.dumps({"claims": [{"n": 1, "verdict": "partly", "reason": "no 'more'"}]}))
    notereview.run(library, overrides=session)
    before = (library / "notes" / "wacc.md").read_text()
    for bad in ("# WACC\n\nno frontmatter [@book, p. 52].\n",                                  # header lost
                before.replace("[@book, p. 52]", "[@book, p. 99]")):                           # a page that does not exist
        monkeypatch.setattr(noterevise, "get_vision_provider",
                            lambda sec, cfg, r=bad: FakeWriter(r) if sec.get("backend") == "fake" else real(sec, cfg))
        (library / ".work" / "revise_notes_cache.json").unlink(missing_ok=True)
        assert noterevise.run(library, writer={"backend": "fake"}, overrides=session) == []
        assert (library / "notes" / "wacc.md").read_text() == before


def test_parse_json_reads_latex_and_newlines_in_reasons():
    from knowlib.providers.base import parse_json
    reply = '```json\n{"claims": [{"n": 1, "verdict": "supported", "reason": "P2 gives $F = S \\times \\frac{1+r_\\$}{1+r}$"},\n' \
            '{"n": 2, "verdict": "partly", "reason": "two\nlines"}]}\n```'
    got = parse_json(reply)["claims"]
    assert got[0]["reason"] == "P2 gives $F = S \\times \\frac{1+r_\\$}{1+r}$"
    assert got[1]["reason"] == "two\nlines"
