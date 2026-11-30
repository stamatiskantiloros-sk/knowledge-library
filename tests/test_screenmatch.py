"""Recorded screens matched to the document pages they show, and handbooks citing those pages."""
from pathlib import Path

from knowlib.handbook.maker import Slide, cite_sources, parse_source, pdf_name
from knowlib.media import screenmatch as sm


def doc(label, pages, unit="slide"):
    return sm.Doc(Path(f"{label}.pdf"), label, unit, [sm.words(p) for p in pages])


DECK = ["Operations management outline design quality deployment group exercise",
        "Product service design integrated process marketing engineering manufacturing functions",
        "Key attributes four products development efforts screwdriver printer car aircraft",
        "Key attributes four products development efforts screwdriver printer car aircraft "
        "supplier pyramid tier suppliers original equipment manufacturer",
        "Facility layout goals workers equipment process entity operate effectively"]


def test_default_labels_name_decks_by_their_numbering():
    assert sm.default_label(Path("2-2_LocationLayout-iMBA_26-27-Students.pdf")) == "deck 2-2"
    assert sm.default_label(Path("1_Intro-Concepts.pdf")) == "deck 1"
    assert sm.default_label(Path("ProductivityAssignment-Operations-2026.pdf")) == "Productivity Assignment Operations"


def test_cite_compresses_pages_into_runs():
    d = doc("deck 2-1", DECK)
    assert d.cite([3]) == "deck 2-1, slide 3"
    assert d.cite([4, 3, 5, 9, 3]) == "deck 2-1, slides 3–5, 9"


def test_the_viewers_page_counter_decides():
    a, b = doc("deck 2-1", DECK), doc("deck 2-2", DECK[:3])
    got = sm.match_screens([("nothing useful here", "Chrome File Edit  4 / 5  84%")], [a, b])
    assert (got[0].doc, got[0].page, got[0].how) == (a, 4, "page counter")
    # a count no document has, a page past the end, and a date are not counters
    assert sm.match_screens([("", "13/11 7 / 9 12 / 5")], [a, b]) == [None]


def test_text_match_prefers_the_build_the_screen_shows():
    d = doc("deck 2-1", DECK)
    early, full = sm.match_screens([
        ("Key attributes of four products and their development efforts: screwdriver, printer, car, aircraft", ""),
        ("Key attributes four products development efforts screwdriver printer car aircraft "
         "supplier pyramid tier suppliers original equipment manufacturer", "")], [d])
    assert early.page == 3 and full.page == 4 and early.how == "text"


def test_unrelated_screens_match_nothing():
    d = doc("deck 2-1", DECK)
    assert sm.match_screens([("Course news forum syllabus VPN instructions library link", "")], [d]) == [None]


def test_a_screen_between_two_matches_of_one_page_takes_that_page():
    d = doc("deck 2-1", DECK)
    screens = [("", "2 / 5"), ("product design integrated process marketing engineering manufacturing plus a long table of "
                               "activities concept planning detail testing refinement ramp production "
                               "articulate market opportunity collect customer needs identify lead users",
                               ""), ("", "2 / 5")]
    got = sm.match_screens(screens, [d])
    assert [m.page for m in got] == [2, 2, 2] and got[1].how == "between neighbours"


def _lecture(tmp: Path) -> Path:
    import pymupdf
    pdf = pymupdf.open()
    for text in DECK:
        page = pdf.new_page(width=800, height=450)            # landscape: slides
        page.insert_text((40, 60), text, fontsize=9)
    pdf.save(tmp / "2-1_Design.pdf")
    from PIL import Image
    assets = tmp / "assets"
    assets.mkdir()
    for i in (1, 2):
        Image.new("RGB", (40, 30), "white").save(assets / f"frame_{i:03d}.jpg")
    md = tmp / "lecture.md"
    md.write_text("---\ntitle: 'Lecture 2: Design'\noriginal_date: '2026-11-13'\n---\n\n# Lecture 2: Design\n\n"
                  "## Slide 1 (00:00–01:00)\n![Slide 1](assets/frame_001.jpg)\n\n**On slide:**\n\nFacility layout goals\n\n"
                  "**Spoken:**\n\nHere we go.\n\n"
                  "## Slide 2 (01:00–02:00)\n![Slide 2](assets/frame_002.jpg)\n\n**On slide:**\n\nCourse news forum\n\n"
                  "**Spoken:**\n\nMoodle.\n", encoding="utf-8")
    return md


def test_relabel_writes_from_lines_and_page_images(tmp_path):
    md = _lecture(tmp_path)
    r = sm.relabel(md, tmp_path, ocr=lambda p: "5 / 5" if p.stem == "frame_001" else "Moodle")
    assert r == {"screens": 2, "page counter": 1, "none": 1}
    text = md.read_text(encoding="utf-8")
    assert "**From:** deck 2-1, slide 5 · 2-1_Design.pdf p. 5 (page counter)" in text
    assert (tmp_path / "assets" / "pages" / "2-1_Design-005.png").exists()
    sm.relabel(md, tmp_path, ocr=lambda p: "5 / 5" if p.stem == "frame_001" else "Moodle")   # redone, not doubled
    assert md.read_text(encoding="utf-8").count("**From:**") == 1
    lec = parse_source(md)
    assert (lec.slides[0].cite, lec.slides[0].document, lec.slides[0].page) == ("deck 2-1, slide 5", "2-1_Design.pdf", 5)
    assert lec.slides[0].page_image == "assets/pages/2-1_Design-005.png" and not lec.slides[1].cite
    assert "· deck 2-1, slide 5]" in lec.slides[0].material()


def slides():
    return [Slide(87, "1:48:08", "1:49:39", cite="deck 2-2, slide 16"),
            Slide(88, "1:49:39", "1:50:59", cite="deck 2-2, slide 17"),
            Slide(89, "1:50:59", "1:52:38", cite="deck 2-2, slide 17"),
            Slide(93, "1:53:07", "1:53:10"),
            Slide(6, "06:49", "13:19", cite="deck 2-1, slide 3")]


def test_citations_name_the_document_page_not_the_screen():
    text = ("A fact (slide 87).\nTwo (slides 87–89).\n*Slides 87–89, 93*\n![Slide 87, 1:48:08](a.png)\n"
            "Table: Slide 6 (Ulrich & Eppinger, 2020)\nMixed (slides 6–7; deck 2-1, slide 4).")
    out = cite_sources(text, slides(), show_times=False)
    assert out.splitlines() == ["A fact (deck 2-2, slide 16).", "Two (deck 2-2, slides 16–17).",
                                "*Deck 2-2, slides 16–17*", "![Deck 2-2, slide 16](a.png)",
                                "Table: Deck 2-1, slide 3 (Ulrich & Eppinger, 2020)", "Mixed (deck 2-1, slides 3–4)."]
    assert "Shown in class at 1:53:07" in cite_sources("*Slide 93*", slides(), show_times=True)


def test_lectures_without_matched_screens_keep_their_slide_numbers():
    plain = [Slide(22, "10:00", "12:00")]
    assert cite_sources("A fact (slide 22).\n*Slides 20–22*", plain) == "A fact (slide 22).\n*Slides 20–22*"


def test_pdf_is_named_by_course_lecture_and_date():
    assert pdf_name("Lecture 2: Product, Service and Process Design", "2026-11-13", "Operations Management") == \
        "Operations Management - Lecture 2 - 2026-11-13.pdf"
    assert pdf_name("Session 3: WACC", "2026-11-12", "Corporate Finance") == "Corporate Finance - Session 3 - 2026-11-12.pdf"
    assert pdf_name("Operations Management review", "", "Operations Management") == "Operations Management review.pdf"


def test_a_range_leaves_out_screens_only_passed_through():
    ss = [Slide(49, "1:06:35", "1:06:49", cite="deck 2-1, slide 29"),      # 14 s: a flick back
          Slide(50, "1:06:49", "1:19:43", cite="deck 2-1, slide 26"),
          Slide(51, "1:19:43", "1:19:45"),                                  # 2 s, no document
          Slide(52, "1:19:45", "1:21:00", cite="pen specification, slide 1")]
    assert cite_sources("*Slides 49–52*", ss, False) == "*Deck 2-1, slide 26; pen specification, slide 1*"
    assert cite_sources("(slide 49)", ss, False) == "(deck 2-1, slide 29)"           # named on its own: kept
    assert cite_sources("(slide 51)", ss, True) == "(shown in class at 1:19:43)"


def test_a_short_screen_of_the_same_run_stays_in_the_range():
    ss = [Slide(13, "28:00", "28:59", cite="deck 2-1, slide 10"),
          Slide(14, "28:59", "29:18", cite="deck 2-1, slide 11"),          # 19 s, the next page: kept
          Slide(15, "29:18", "31:00", cite="deck 2-1, slide 12"),
          Slide(16, "31:00", "31:05", cite="deck 2-2, slide 1")]           # 5 s, another deck: left out
    assert cite_sources("*Slides 13–16*", ss, False) == "*Deck 2-1, slides 10–12*"


# The lecturer presented a 6-page version of a deck; the posted one has 8: pages 3 and 4 were inserted.
POSTED = ["Agenda capacity planning questions strategies time management outline today",
          "Capacity definitions maximum output operating unit machine factory team worker",
          "Solution truck companies efficiency utilization percentages verdict bad good",
          "Solution graphs design effective actual output bars three companies",
          "Capacity cushion extra capacity offset demand uncertainty percentage utilization",
          "Services design capacity restaurant hospital call center software theoretical",
          "Home exercise eduportal break even healthy snacks",
          "Takt time pulse business interval demand available time customer"]


def test_a_counter_of_another_version_is_read_through_its_neighbours_offset():
    d = doc("deck 3", POSTED)
    screens = [(POSTED[4], "3 / 6"),                 # text: page 5 at presented counter 3 -> offset 2
               ("", "Chrome 4 / 6"),                  # nothing readable: 4 + 2 = page 6
               (POSTED[7], "6 / 6")]                  # text: page 8 at counter 6 -> offset 2 here too
    got = sm.match_screens(screens, [d])
    assert (got[1].page, got[1].how, got[1].sure) == (6, "page counter, offset", True)


def test_no_offset_across_inserted_pages_and_guesses_are_marked():
    d = doc("deck 3", POSTED)
    screens = [(POSTED[1], "2 / 6"),                  # offset 0
               ("design capacity graphs truck efficiency utilization percentages", "3 / 6"),
               (POSTED[4], "4 / 6")]                  # offset 1: a page was inserted in between
    got = sm.match_screens(screens, [d])
    assert got[1] is None or (got[1].how == "between neighbours" and not got[1].sure)


def test_a_screen_scrolled_between_two_pages_does_not_trust_its_counter():
    d = doc("deck 3", POSTED)
    # offset 0 on both sides; the middle screen's counter says 6, but it shows page 5's words
    screens = [(POSTED[3], "4 / 9"), ("capacity cushion extra offset demand uncertainty", "6 / 9"),
               (POSTED[6], "7 / 9")]
    got = sm.match_screens(screens, [d])
    assert got[1].page == 5 and got[1].how == "text"


def test_pages_checked_by_eye_win(tmp_path):
    md = _lecture(tmp_path)
    (tmp_path / "session.yaml").write_text("screen_pages: {1: 3, 2: null}\n", encoding="utf-8")
    r = sm.relabel(md, tmp_path, ocr=lambda p: "5 / 5")
    assert r == {"screens": 2, "checked": 1, "none": 1}
    lec = parse_source(md)
    assert (lec.slides[0].cite, lec.slides[0].how, lec.slides[0].guessed) == ("deck 2-1, slide 3", "checked", False)
    (tmp_path / "session.yaml").write_text("screen_pages: {7: 3}\n", encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="no screen 7"):
        sm.relabel(md, tmp_path, ocr=lambda p: "")


# ---- links from the handbook to the document pages it cites ------------------------------------

def blank_pdf(path, pages):
    import pymupdf
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    doc.save(path)


def linked_library(tmp_path):
    from knowlib.handbook.links import documents
    lec = tmp_path / "Lecture 2"
    lec.mkdir()
    blank_pdf(lec / "2-2 Layout (v2).pdf", 19)
    blank_pdf(lec / "2-1_Design.pdf", 34)
    out = tmp_path / "Handbooks" / "lecture-2"
    out.mkdir(parents=True)
    ss = [Slide(87, "1:48:08", "1:49:39", cite="deck 2-2, slide 16", document="2-2 Layout (v2).pdf", page=16),
          Slide(6, "06:49", "13:19", cite="deck 2-1, slide 3", document="2-1_Design.pdf", page=3),
          Slide(9, "13:19", "14:00", cite="handout, page 2", document="not-there.pdf", page=2),
          Slide(93, "1:53:07", "1:53:10")]
    return documents(ss, [lec], out)


def test_documents_are_linked_by_a_path_from_the_handbook(tmp_path):
    assert linked_library(tmp_path) == {"deck 2-2": ("../../Lecture%202/2-2%20Layout%20%28v2%29.pdf", 19),
                                        "deck 2-1": ("../../Lecture%202/2-1_Design.pdf", 34)}


def test_cited_pages_link_to_the_page_of_the_document(tmp_path):
    from knowlib.handbook.links import link_sources
    docs = linked_library(tmp_path)
    a, b = "../../Lecture%202/2-2%20Layout%20%28v2%29.pdf", "../../Lecture%202/2-1_Design.pdf"
    text = "\n".join(["A fact (deck 2-2, slide 16).", "*Deck 2-2, slides 13–16*", "Two (deck 2-2, slides 16, 18).",
                      "Mixed (deck 2-1, slide 26; deck 2-2, slide 1).", "| x | (deck 2-1, slide 3) |"])
    out, made = link_sources(text, docs)
    assert out.splitlines() == [
        f"A fact ([deck 2-2, slide 16]({a}#page=16)).",
        f"*[Deck 2-2, slides 13–16]({a}#page=13)*",
        f"Two (deck 2-2, slides [16]({a}#page=16), [18]({a}#page=18)).",
        f"Mixed ([deck 2-1, slide 26]({b}#page=26); [deck 2-2, slide 1]({a}#page=1)).",
        f"| x | ([deck 2-1, slide 3]({b}#page=3)) |"]
    assert made == 7
    assert link_sources(out, docs) == (out, 0)                       # finishing again adds nothing


def test_only_what_is_certain_is_linked(tmp_path):
    from knowlib.handbook.links import link_sources
    docs = linked_library(tmp_path)
    a = "../../Lecture%202/2-2%20Layout%20%28v2%29.pdf"
    same = ["![Deck 2-2, slide 16](assets/fig_016.svg)",              # an image's alt text
            "## Deck 2-2, slide 16",                                  # a heading
            "A page the file lacks (deck 2-2, slide 40).",            # 19 pages
            "A file that is not there (handout, page 2).",
            "No document (shown in class at 1:53:07).",
            "```\n(deck 2-2, slide 16)\n```",
            "Another deck (deck 2-22, slide 3) and (mydeck 2-2, slide 3)."]
    for line in same:
        assert link_sources(line, docs) == (line, 0), line
    # a number that words follow is not a page, and a time is not one either
    assert link_sources("(deck 2-2, slide 4, 3 machines)", docs)[0] == f"([deck 2-2, slide 4]({a}#page=4), 3 machines)"
    assert link_sources("(deck 2-2, slide 16, 14:32)", docs)[0] == f"([deck 2-2, slide 16]({a}#page=16), 14:32)"
    assert link_sources("(deck 2-2, slide 16)", {}) == ("(deck 2-2, slide 16)", 0)


def test_finish_links_the_handbook_and_prints_the_pdf_without_links(tmp_path, monkeypatch):
    import json
    from PIL import Image
    from knowlib.handbook import maker
    lec = tmp_path / "Lecture 3"
    (lec / "assets").mkdir(parents=True)
    Image.new("RGB", (40, 30), "white").save(lec / "assets" / "f.jpg")
    blank_pdf(lec / "3_Capacity.pdf", 5)
    (lec / "Lecture 3.lecture.md").write_text(
        "---\ntitle: T\n---\n## Slide 1 (00:00–01:10)\n"
        "![Slide 1](assets/f.jpg) · [full resolution](assets/f.jpg)\n"
        "**From:** deck 3, slide 4 · 3_Capacity.pdf p. 4 (page counter) · [page image](assets/pages/3_Capacity-004.png)\n\n"
        "**On slide:**\n\nCapacity is the maximum rate of output.\n\n**Spoken:**\n\n[00:01] Capacity is a rate.\n",
        encoding="utf-8")
    out = tmp_path / "Handbooks" / "lecture-3"
    out.mkdir(parents=True)
    (out / ".lecture.json").write_text(json.dumps({"folder": str(lec / "Lecture 3.lecture.md"), "source_id": "s", "key": "k"}))
    (out / "brief.md").write_text("Capacity is the maximum rate of output.", encoding="utf-8")
    (out / "draft.md").write_text("# T\n\nCapacity is the maximum rate of output (slide 1).\n\n*Slide 1*\n", encoding="utf-8")
    printed = {}
    monkeypatch.setattr(maker, "_export", lambda out, *a, body=None, **k: printed.update(body=body))
    result = maker.finish(tmp_path / "Handbooks")[0]
    book = (out / "handbook.md").read_text(encoding="utf-8")
    assert result["source_links"] == 2
    assert "([deck 3, slide 4](../../Lecture%203/3_Capacity.pdf#page=4))" in book
    assert "*[Deck 3, slide 4](../../Lecture%203/3_Capacity.pdf#page=4)*" in book
    assert "](" not in printed["body"] and "(deck 3, slide 4)" in printed["body"] and "*Deck 3, slide 4*" in printed["body"]

    (lec / "_knowlib").mkdir()                                       # the library turns the links off
    (lec / "_knowlib" / "config.yaml").write_text("handbook: {source_links: false}\n", encoding="utf-8")
    assert maker.finish(tmp_path / "Handbooks")[0]["source_links"] == 0
    assert "](" not in (out / "handbook.md").read_text(encoding="utf-8")
