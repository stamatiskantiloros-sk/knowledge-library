# Handbook creator: design

Status: design final, 2026-11-01. Everything here is built and tested on one lecture except where a section says **Not built**.

This document is meant to be enough to rebuild the handbook creator from nothing. The code is the reference for exact details: `src/knowlib/handbook/maker.py`, `src/knowlib/media/select.py` and `src/knowlib/ingestors/media.py`.

## 1. Purpose

A handbook is one book for one lecture. It is the study material for a student who has no time to go through everything a course contains, so it records what the professor taught, because that is what was covered in class and what the professor considers important.

Requirements, in order of priority:

1. **Correct.** Accuracy comes before speed and cost.
2. **Faithful.** The book follows the lecture in order and gives each topic the space it got in class.
3. **Self-sufficient.** A student can read it instead of watching.
4. **Deeper only when critical.** Other course material enters only when the student cannot follow without it.
5. **Auditable.** Every correction, added note and open doubt is recorded.

## 2. Principles

These came from testing. Section 12 gives the evidence.

- **The lecture is the spine.** Course materials never set the structure or the content of the body.
- **Different models for different jobs.** A fast model reads video. The strongest available model writes. A model of another family reviews, and the strongest judges each of its flags.
- **Nothing grades itself.** Every sentence, number, table and figure is checked by something that did not produce it: code, the original image or transcript, a second model or the user. See [adversarial-review.md](adversarial-review.md).
- **The image outranks the text.** Machine readings of slides are drafts, and the frame decides.
- **Code checks what code can check.** Numbers, table shapes and quotes are verified mechanically. The writer's own confidence is not evidence.
- **Keep the lecturer's words, even when wrong.** An error stays in the text and gets a labelled note.
- **Anything added is labelled.** Text not from the lecture sits in a "Note (not from class)" line with its source.
- **Summaries find things, they do not replace them.** Anything used in the book is read from the original.

## 3. Pipeline

```
 lecture video + subtitles ─┐
                            ├─ 1. INGEST (local) ──> sources/<id>/source.md + frames
 PDFs, web, office, books ──┘                                  │
                                                               │
 books only: 1b. DIGEST (fast model, once) ──> digest.md       │
                                                               ▼
                            2. PREPARE (knowlib) ──> <output>/<lecture>/brief.md
                                                               │
                            3. WRITE (strongest model, as an agent)
                               reads brief, frames, materials
                               writes draft.md + corrections.md
                                                               │
                            4. FINISH (knowlib) ──> handbook.md, review.md, <title> - <date>.pdf
                                                               │
                            5. Resolve "To check"; optional review by another model
                               family, section by section; finish again
```

| Stage | Who runs it | Where | Cost |
|---|---|---|---|
| Ingest | knowlib, fast and strong models | Local | Time only |
| Digest (books) | Fast model, or a session subagent | Local, or session | About 30 minutes per 100 pages with a small local model |
| Prepare | knowlib | Local | Seconds, plus any new ingestion |
| Write | The strongest available model, as an agent | Agent session | Session limits |
| Finish | knowlib | Local | Seconds |

No API key is needed. Writing needs someone to start it in a session, so it does not run unattended as ingestion does. An unattended version would call an API model through the same brief, at a cost that grows with the lecture's length.

## 4. Stage 1: ingestion

Ingestion belongs to knowlib and knows nothing about handbooks. Its only contract with the handbook is `source.md` (section 5).

**Models.** An OpenAI-compatible server serves two vision models. With `manage_lms: true` knowlib loads and unloads them, so only one is in memory at a time and ordinary hardware can run it.

- **Fast model:** decides keep or drop. Each dropped frame is listed at the end of `source.md` with a thumbnail and the model's reason.
- **Strong model:** reads frames and captions the hard slides. Tested with a 16K context, `parallel: 1` and a 450 s timeout.

Exact model ids live in `config.yaml`. Choose models by testing them on your own frames (section 12).

**Lecture steps:**

1. Transcript: the lecture's own `.srt`/`.vtt` if present, otherwise local speech-to-text.
2. Frames at 1 fps with ffmpeg at native resolution.
3. Group frames by pHash (threshold 6) with SSIM as a backup check (0.985).
4. The fast model decides keep or drop for every group, before any reading. The prompt asks only whether a frame has content, and says samples are expected to look alike.
5. Release the fast model. The strong model reads the richest sample of each kept group, chosen by OCR word count. A reply cut off by the token limit is discarded. A failed reading falls back to raw OCR, and the slide is marked `On slide (OCR)`.
6. Code decides what supersedes what: a slide, code or whiteboard frame that keeps at least 90% of the previous frame's text replaces it. Then repeats are merged.
7. OCR cross-check with Apple Vision and Tesseract. A slide is flagged only when both disagree with the model.
8. Captions: the strong model for every slide in the tested library (`caption_model_types: all`). The generic default gives it only tables, charts, Markdown tables and flagged slides, and the fast model the rest. A stalled strong model falls back to the fast model. Before the strong model loads, knowlib checks it fits in free memory and stops with the names of the largest apps if it does not.

**Session reader (optional).** `knowlib process --reader session` replaces the strong model with subagents of an agent session, with no API key. Frame decisions stay local. Reading then runs in passes: knowlib lists its jobs in `.work/agent/jobs.json` and stops, subagents write one answer file per job, and the next run continues. A stronger session model reads tables, charts, code, whiteboards, diagrams and demos and writes the hard captions; a smaller one reads the rest. On 11 test frames the stronger one matched or beat the strong local model, and the smaller one missed one chart axis. On a real 3:42 lecture with 26 frame groups, reading and captions took a few minutes against an expected hour or more. It sends frames off the machine, so `local_only` refuses it.

**Other materials** go through the pdf, office, web and text ingestors. PDF uses Docling with PyMuPDF as a fallback.

**Directories.** `knowlib process --input <folder> --layout "{course}/{date}/{name}"` ingests any folder. Fields: `course`, `folder`, `name`, `date`. The layout is a tree of symlinks in `organized/`. Real data stays in `sources/`, so changing the layout breaks no citation and needs no reprocessing. Keys from `--input` carry the folder name, so same-named files in different courses stay apart.

**Speed.** With local models, time follows the slide count, not the video length: about 4–4.5 minutes per slide in testing. A slide-based 5.5-minute lecture took 72 minutes, and a screen recording of 7.7 minutes took 4.6 hours, because it held four times the slides.

## 5. The contract: source.md

```markdown
---
id: <slug>-<8 hex>
title: ...
flags: ['slide 3 (00:05): OCR disagreement', ...]
---
## Before the first slide            (optional: speech before slide 1)

## Slide 10 (02:36–02:58)
![Slide 10](assets/view/frame_010.jpg) · [full resolution](assets/frame_010.jpg)
> **OCR check:** the vision model's text and classic OCR disagree (...).   (only if flagged)

**On slide:**                        (or **On slide (OCR):** if the reading failed)

**OCR text (apple-vision):**         (flagged slides only; also tesseract)

**Figure:** caption. *(table)*

**Spoken:**

[02:37] transcript with timestamps
```

`parse_source()` turns this into `Slide` objects with `n, start, end, text, caption, spoken, frame, flagged, from_ocr, ocr`. The handbook depends on these labels, so changing them means changing the parser.

`manifest.json` maps each input key to `source_id`, `ingestor` and `status`. A lecture is an entry with `ingestor == "media"`. Every other finished entry is course material.

Lectures sort by a date in the key if there is one (`2026-10-31` or `31-10-2026`), then in natural order, so lecture 2 comes before lecture 10. Undated keys sort after dated ones.

## 6. Stage 2: prepare

```bash
knowlib handbook -L <library> --prepare --output <target> --only "<lecture>" [--input <course folder>]
```

It ingests anything new first. Other videos are skipped unless they match `--only`, and `--only` ignores case but must match the path text, including hyphens. If nothing matches, it stops with an error. Then it writes:

```
<target>/<lecture-slug>/
  .lecture.json      {"folder": source folder, "source_id": ..., "key": ...}
  brief.md
```

`brief.md` contains, in order:

1. The writing rules (section 7).
2. Every slide: full-resolution image path, FLAGGED marker, a marker if the text is raw OCR, slide text, caption, transcript, classic OCR.
3. The six closest course passages, 1,200 characters each, scored by shared words of five or more letters; a passage needs at least five shared words.
4. The path of every ingested course material, to search with `rg`.

## 7. Stage 3: writing rules

This is the text of `BRIEF_RULES`, which heads every brief.

```text
You are writing the study book of one recorded lecture: a synthesis of what was taught, for a student who will read it instead of attending. It follows the order in which the lecturer built the subject, but it is organised by idea, not by slide. The slides and what was said, below, are your sources, not your outline.

What the book is
1. Read everything below first: every slide, everything said, the course-material passages. Then write draft.md beside this brief: a # title, then ## sections, one per idea or topic, in the order the lecture develops them. Slide boundaries decide nothing: a section can draw on several slides and minutes of speech, or on a single remark.
2. Synthesise. Say what was taught as clearly and briefly as it can be said: its definitions, examples, reasoning and numbers. Merge what was said in several places, and make the connections between ideas explicit where the lecture implies them. Choose the form that serves understanding (a definition, a short worked example, a comparison table, a line on why it matters), not the form of the slide. Each idea appears once.
3. Teach only what the lecture taught. No summaries of your own, no links ahead, no comments on the method; attribute to the lecturer only what the transcript says. "What it shows" is an automatic description of a slide, never a source of claims.

Slides: text or picture, never both
4. Show a slide (write [[slide N]] on its own line) only where its picture carries what words cannot do as well: a model, a chart, a process or flow diagram, a table of data. The text around it then adds only what the picture does not say: the point, and what the lecturer said about it. A slide that is a list, a definition or a statement is written into the text and not shown.
5. Show each slide at its clearest: look at the slides before and after it, and pick the step where everything is visible and nothing covers it (not a dimmed build or a slide with an overlay); where a later slide repeats an earlier one and adds to it, show only the later one.
6. Cite the slides. After a definition, figure or fact taken from a slide, add a short "(slide N)", sparingly: once per fact, not after every sentence. End each section with its sources in italics on a line of their own: *Slides 10–13*. Never write "on the slide", "the slide says" or "Slide:": the citation and the arrangement show where things come from.
7. Open the image of every flagged slide, every slide with a table, formula, chart or diagram, and every slide whose text looks wrong. The image decides. List each correction in corrections.md: slide, what the text said, what the image shows.

Accuracy
8. Copy every number, formula and table exactly. Do not compute, count or total anything that was not shown or said. Use LaTeX for formulas and Markdown tables with the same number of cells in every row.
9. State things exactly as strongly as the source does: keep its hedges and its wording of degree ("that's a problem", not "it fails"; "can", "often", "may"). Do not upgrade an example into a rule or a reason into a definition.
10. Keep the lecturer's scope and qualifiers. "In general X, but not when Y" stays that, never "not X". A remark about one setting (personal life, one company, one example) is not stretched to another (business, every company). A number stays with what it was said about: "7 or 8 of 10 decisions in personal life involve money" does not become a claim about decisions at work.
11. Where the lecturer contradicts a slide, a course document or something said earlier (a grade weight that differs from the syllabus), give both, each with its source, and point the student to the document. Do not silently pick one.
12. Leave out what is incomplete: a name, reference or point the recording lost or garbled is dropped, not reported with a note about the gap.
13. If the lecturer says something wrong, keep it and add a note saying so, plainly.
14. Add knowledge from outside the lecture only where a student would otherwise trip: a line starting "> **Note (not from class):**", one or two sentences, naming its source; for a book, also its page, from the `<!-- page N (pdf M) -->` line above the passage (N is the printed page). The passages below are the closest matches only: search all the course materials, listed at the end, to find and verify a note.
15. A slide marked "Not discussed in the recording" was not taught in what was recorded: leave it out. Where a section cannot make sense without it, say in one line that it was shown but not discussed.

People
16. Call the speaker "the lecturer", without he or she.
17. Keep the class's ideas, never as the lecturer's. Student presentations and the class discussion are material: keep their question, findings, arguments and answers, attributed to "the team" or "a student", and keep the lecturer's response as the lecturer's point. Never credit a student's point to the lecturer. Leave out chatter, small talk and rounds of guesses that carry no idea. Muting the class means rule 18: no one in the room is identified.
18. Name no one in the room. Students, staff and guests are "a student", "a colleague"; never write a name, email, employer or other personal detail of anyone there, even where the transcript or a slide shows one ([a person] marks a name taken out). Companies, organisations and public figures the lecture names are named.

Style
19. Be condensed: terse bullets, one idea each, fragments where they read well, short plain sentences elsewhere. No restating, no connective padding, no anecdotes or class chatter that carry no idea. Course admin only as far as a student must know it: grading, exam format and allowed aids, required readings, textbooks in one line. As a guide, about a third of the transcript's length or less (roughly 30 words per minute of lecture).
20. Be simple, focused and precise. Name what the lecture names: companies, products, places, years and numbers; never blur them into stand-ins ("a truck maker", "big customers"). Plain words a student understands without decoding: no shorthand labels or symbols in place of words ("Pick:", "=" for "means").


Check before finishing
21. Check the draft claim by claim against its sources: for each claim find the transcript passage (its time) or the slide it comes from and read it again. Fix or remove anything the passage does not say, or says less strongly, more narrowly or about something else. Check every number with what it was said about, and every place the lecturer and a document disagree (rule 11).
22. The finish step lists, under "To check" in review.md, sentences with absolute words (always, never, every, only, not...) whose source passage hedges. Reread each passage and fix the sentence, or leave it if the lecturer said it that strongly, then finish again.
23. A "Speech check" line under what was said marks a passage that a second speech model heard differently, on a name, a number or a negation. Take neither version on trust: confirm the word from a slide or document. If nothing confirms it, leave the detail out or write the point without it, and say so in corrections.md.

When done, run: knowlib handbook --finish --output <the folder above this one>
```

Rules 10, 11, 21 and 22 come from a reader's check of a finance lecture's handbook: the professor said 7 or 8 of 10 decisions involve money about personal life, and the draft had made it a claim about business; "markets are in general efficient, but not when people act irrationally" had become "the market is not efficient because people are not rational"; a grade weight said in class (20%) disagreed with the syllabus (30%) and the draft gave only one. Each was a qualifier, a scope or a second source dropped, which the number check cannot see, so the writer rereads every claim against its passage before finishing.

The writer also produces `corrections.md`, listing each place an image overrode the ingested text. Any recalculation is run as code, not done mentally. During testing a mental sum wrongly suggested the slide's 55.6 was an error, and running it showed the slide was right.

## 8. Stage 4: finish

```bash
knowlib handbook --finish --output <target>
```

It runs on every folder with both `.lecture.json` and `draft.md`, and can be repeated. Checks:

| Check | Rule | Reports |
|---|---|---|
| Unsupported numbers | Every number of two or more characters in the body must appear in the brief. Note lines and `[[slide N]]` are skipped. | "numbers no source supports" |
| Table shape | Every row of a Markdown table has the same number of cells. | "a table has rows of different lengths" |
| Lost tables | Numbers in a slide's Markdown table must be in the text or on a slide whose image is shown. | "table numbers not in the text" |
| Images | Each `[[slide N]]` must be a real slide. | "marker for slide N has no image" |
| Dropped hedges | A sentence with an absolute word (always, never, every, only, not...) and no hedge, whose closest source sentence among the slides the section cites (two or more shared words of five letters) hedges (in general, but, may, often...) and does not use that word. Noisy by design: a pointer for the writer to reread, not a finding. | "absolute claim, hedged source" with the passage's slide and time |

Number comparison uses `numbers()` from `media/ocr.py`, which normalises Unicode, strips trailing punctuation and reads a comma as a decimal point.

It then writes:

- `handbook.md`: the draft with `[[slide N]]` replaced by images copied into `assets/`, and each cited document page linked to its PDF (section 20).
- `review.md`: To check, Corrections made from the images, Slides the OCR check flagged.
- the PDF, named after the lecture and its date (section 19): pandoc produces standalone HTML with MathML, and headless Chrome or Chromium prints it. WeasyPrint is not used because it does not render MathML.

## 9. Output layout

```
<target>/<lecture-slug>/
  brief.md  .lecture.json        input to the writer
  draft.md  corrections.md       written by the agent
  handbook.md  <title> - <date>.pdf   the book
  review.md                      what to check, what was corrected
  assets/                        images the book uses
```

A planned standard setup is one folder per course holding materials and lectures, passed with `--input`, and a separate target folder for books. Folder names of the form course and lecture date sort correctly.

## 10. Digest for books

Whole books are too long to pass to the writer for each lecture, and search alone can miss a concept named differently from the lecture. `knowlib digest` writes `sources/<id>/digest.md` once per book; the brief lists it beside the book.

1. **Trigger:** a PDF of 100 pages or more (`digest.min_pages`) whose ingestion found an outline.
2. **From the PDF itself, exact:** the contents and the list of tables and figures, with printed page numbers, from `assets/outline.json`. Ingestion marks every page `<!-- page N (pdf M) -->` with the book's own page label.
3. **From a model, one part at a time:** key terms, formulas and worked examples, each with its page. A part is a chapter, split at its sections when longer than 120,000 characters (about 30K tokens), so a fast model with a moderate context can read it.
4. **Loops:** a reply that repeats the same items three times or more is a loop. The repeats are dropped. With `fallback_model` set (a stronger model, with reasoning off), that part is read again once the fast model has finished the book and been unloaded, in pieces of 60,000 characters, and the replies are merged under the three headings. A part that still loops carries a warning to search the book. If the fallback cannot load or stalls, the first reply is kept with its warning.
5. **Checks:** items citing a page outside their part are marked ⚠.
6. **Reuse:** replies are cached in `.work/digest/`, and the hash of `source.md` decides when to redo the digest.
7. **Use:** the writer finds pages in the digest, then reads them in `source.md`. A note cites the book and its printed page, never the digest.

`--reader session` hands the parts to a session subagent instead, never for `local_only` material.

**Test book:** a 654-page corporate finance textbook.
- Ingestion took 8.4 minutes. It found 422 formulas; all were filled from the text layer, which keeps the symbols but not fractions or sub- and superscripts.
- A small fast model wrote the digest in about 3½ hours locally (about 30 minutes per 100 pages).
- Page accuracy, measured by finding each item's name on its cited page: in one chapter 26 of 30 items were on the page and 4 one page off; in another, 128 of 133 on the page and 5 one off.
- Loops: the fast model looped on 7 of the 29 parts, each time running to the 8,000-token limit, while the longest healthy reply was about 2,000 tokens. A stronger fallback model reread the 7 in 12 pieces, with no loops left.
- Across the book the fallback's rereads put 98% of items on the cited page, the fast model's other parts 87%, most of the rest one page off. The stronger model also found more per part.
- Reasoning: on one half-chapter, the fallback's thinking took 76% of its output and twice the time. With `reasoning_effort: none` it was twice as fast and found more items, all on the right page. Some models ignore `reasoning_effort: none` and spend their whole budget thinking without answering: test it.
- Every prompt named its part as "part X of N", so re-splitting the book changed every prompt and the cache missed: a rerun meant to take seconds took hours. A part's prompt now names only its chapter and pages, so re-splitting rereads only the parts that changed.
- On one chapter where both models finished, the fast model listed more items and the stronger one was more exact; each found real concepts the other missed. So a digest is a finding aid, never a complete index.
- A large local model that only partly fits in free memory becomes several times slower and can time out: run such stages on a quiet machine.

## 11. Privacy

Stages 1, 2 and 4 are local. Stage 3, and the digest when given to a session, send lecture text, frames and materials to the agent's model provider.

- Material ingested with `local_only` stays out unless the user agrees for that lecture.
- Handbooks for confidential lectures can use the local writer (section 13).
- Confidentiality is a per-course decision.

## 12. Evidence

**Choosing a reader.** Models were scored on 8 frames against the images. Larger reasoning models scored highest but ran slowest. Quantisations that pushed the machine into heavy swap were unusable, so test memory use as well as accuracy.

**What changed the design:**

| Failure | Evidence | Decision |
|---|---|---|
| Model merged build-up slides | Keep/drop gave 22→8 and 62→21 | Model judges content only; code decides supersede |
| The fast model invented text | "Verification of Totals", a Total row, a missing Expected table | The strong model reads every kept frame, from the richest sample |
| Repetition loop | 12,019 characters on one frame | Discard replies cut off by the token limit |
| Materials leaked into the body | v1 wrote the whole test in "Background" and invented a Kendall transition, because the course PDF held the same example | Sections written without materials; materials added afterwards |
| Table cut at a chunk edge | v1 lost the row with 5.991 | Lost-table check |
| Sections repeated each other | v2 repeated the flight table | Agent writes the whole book at once |
| Context caused padding | v3 grew 14% with unstated claims | Rule against links and summaries |
| Table misaligned | v3 put 5.991 under the wrong heading | Table-shape check |
| Local writer missed errors | The strong local model never noticed the alpha error or the rounding issue | The strongest model writes, reading the images |

**Handbooks of one test lecture:**

| Version | Writer | Words | Result |
|---|---|---|---|
| v1 | Local | 3,339 | Leaked, invented content, lost table row |
| v2 | Local | 2,064 | Faithful, repeated tables, 1 unneeded note |
| v3 | Local | 2,355 | Padded, misaligned critical-values table |
| v4 | Local | 1,843 | Clean table, one pointer to a repeated table, 1 unneeded note, missed the errors the agent found |
| Agent | Strongest model | 981 | Clean checks, 3 notes, 4 corrections logged |

**Time for a handbook.** Local model: about 65 minutes for 10 sections. The agent: minutes, in the session. Rough projections for a 90-minute lecture: 20–50 hours of ingestion.

## 13. The local writer

`knowlib handbook --output <target>` without `--prepare` still writes the whole book with the strong model. It stays for confidential lectures only, because it is weaker. It plans chapters, writes each section from its own slides, checks numbers and tables with one automatic rewrite, adds at most one checked note per section, then exports. Replies are stored in `.cache.json`, so an interrupted book resumes. Settings are in the `handbook` section of `config.yaml`.

## 14. Rebuilding

1. Install: a Python 3.11+ venv with `pip install -e ".[docs]"`, plus ffmpeg, tesseract, pandoc, Chrome or Chromium, a model server and ripgrep (`scripts/install-mac.sh` does this on macOS).
2. `knowlib init <library>`, then set `config.yaml` as in section 4.
3. Make the models available on the server under the ids the config names, and run `knowlib models --check`.
4. Run the tests: `python -m pytest -q tests`.
5. Run sections 6–8 on one short lecture and compare with its slides.

To rebuild without knowlib, keep these in order of importance: the separation of reading and writing, the rules in section 7, the checks in section 8, and the `source.md` structure.

The operating procedure for agents is Procedure 3 in the library's `CLAUDE.md`, whose template is `src/knowlib/templates/CLAUDE.md`.

## 15. Known limits

- Few lectures have been through the full agent route. Screen-heavy lectures are untested.
- Lectures in other languages, and in mixed languages, have not been tested.
- A long lecture may take several sessions of reading frames. The brief asks for images of flagged, table and formula slides, and on screen recordings nearly every slide is flagged.
- OCR flags are noise on screen recordings: 58 of 65 slides on one test lecture, and false alarms on the two checked.
- A recurring-text filter still lets some interface text through.
- A failed frame reading leaves junk OCR in `source.md`, as on one test lecture's first slide. The handbook leaves it out or reads the image.
- Web pages with almost no content, and CSV files whose delimiter cannot be detected, fail ingestion. This is harmless for placeholder pages, but failures should be read.

## 16. Lessons from the first full handbook

A 95-minute lecture recorded as audio only, with a 65-slide deck, went through every step below, one step at a time, each inspected before the next started.

**Ingestion**
- Audio without video: `session.yaml` names the deck (`slides:`), `skip_slides` leaves out what must never be used (a class list), and the aligner matches speech to slides by their text. Its boundaries are often 10–30 s late, so every boundary is checked against the transcript and the slide text and recorded in `slide_starts`, each with a short quote, so reruns keep them.
- Transcription on the machine, with a larger speech model over a faster one for names and terms; `start_s` skips the room before class; the glossary (terms taken from the slides) is kept on every transcription window, which corrected most misheard company names.
- Figures go to a remote model only after local OCR finds no personal information on them.

**Writing and review**
- One model writes (a session model), a different family reviews, and the strongest model judges every flag against the slides and transcript before anything changes; a writer never judges its own text.
- The review is section by section, one section or note per request: batching six notes per request caught 5 of 16 planted errors, one per request caught 12.
- Names, emails and personal details are taken out of everything sent to a remote model and out of the book; the finish step checks the text and, by OCR, every image.
- Condensing is its own pass, and is reviewed again: it reintroduced two overstatements the first review had fixed.
- The flags worth acting on were nearly all overstatements: a hedge dropped, an example turned into a rule, a reason called a definition, a lecturer's addition credited to the slide. Rules 6, 9, 12, 17, 19 and 20 of the brief come from these and from the reader's notes: be condensed, let the layout show the source (never "on the slide"), plain words instead of shorthand labels, no stronger than the source, leave out what the recording lost rather than noting the gap, mute the class: students' answers in a round of guesses are not the lecturer's teaching (one draft had credited a student's suggestion to the lecturer as a "top priority"; the transcript showed the lecturer's own picks later).
- Rule 17 first left students out altogether, and a Lecture 2 draft dropped a team's whole presentation on Nvidia's dependence on its CEO. The reader wanted it: a presentation and the class discussion are course material. The rule now keeps their content, attributed to the team or a student, and muting the class means only that no one is identified (rule 18).

**Length and layout**
- About 2,700 words for 95 minutes of lecture read well: roughly 30 words per minute, a third of the transcript.
- Page count is mostly layout: the same text took 22 pages with full-width slides and 8 in two columns with slides at column width. Showing several styles side by side, then a live palette and typeface picker on the chosen layout, made the choice easy.
- Pick each slide image at its clearest: in the first draft five of 22 were a dimmed animation step, a slide with an overlay banner, or an earlier slide that a later one repeats and extends (brief rule 5).
- The PDF is checked page by page: no slide split across pages, no text squeezed beside stacked slides, no near-empty last page, one typeface throughout. Justified columns need the page language declared, or Chrome does not hyphenate and leaves wide gaps.
- Recording times are left out of captions and section endings when the reader does not need them (`show_times: false`); only ranges of times (with a colon) are removed, so *Slides 13, 16–17* keeps its slides; a byline goes once under the title, not on every page.

## 17. Figures in the handbook's style

A slide screenshot carries the slide's colours, fonts and decoration into the book, and is often less clear than it could be. `knowlib figures` redraws the slides a draft shows. The strong model directs and judges; cheap models and open-source tools do the work.

| Step | Who | What |
|---|---|---|
| Decide | the agent | Per slide shown: redraw, table, keep the slide (a photo or real artefact), or drop it (the text already says it). |
| Brief | the agent | `brief.json`: the idea, the form, the tool, every label and number copied exactly, the layout, the emphasis. |
| Draw | `handbook.figures.writer` (a cheap model) | Writes code for the tool. A render error goes back to it (`compile_retries`). |
| Render | Graphviz, Mermaid, d2, Typst, matplotlib, Vega-Lite | SVG and PNG in the theme (`handbook.figures`: font, main, accent, tint, column width). |
| Check | script | Every label appears in the figure's text; no personal information in a prompt or a figure (the figure is not made if there is). Matplotlib code may import only matplotlib and numpy and touch no files. |
| Compare | `handbook.figures.checker` (a vision model) | The figure beside the slide: missing or wrong content, reversed arrows, unreadable text. |
| Revise | `handbook.figures.reviser` | Up to `revisions` rounds with the label misses and the checker's issues. |
| Judge | the agent | Looks at each figure beside its slide; fixes small things by hand (`knowlib figures render`); writes `verdict.json`. |
| Show | `knowlib figures sheet` | `review.html`: slide, figure, idea and verdict side by side, for the user to look over. The agent's `accept` verdict places the figure; the user can overrule it afterwards. |
| Place | `knowlib handbook --finish` | An approved figure replaces the slide at its printed size. Typst figures go in as SVG: vector, so text and lines stay sharp at any zoom (the PNG at 300 ppi looked soft on screen beside the text). Typst's SVG draws text as paths, so no fonts are needed. The PNG is copied beside it for the privacy check's OCR. Figures from the other tools go in as PNG. Because the SVG has no text, the words from the figure's PDF (`fig_NNN.text.json`) are laid over it as transparent text at the same places and sizes, so Ctrl+F finds and highlights them and they can be copied; the figure looks the same. The layer uses pt sizes, not container units: `container-type` changed how Chrome balanced the columns. |
| Tidy | `knowlib handbook --finish` | Chrome adds an empty page when two columns end exactly at the foot of the last page; trailing pages with only a page number are removed. |

**Choices and findings**
- **Tool by form.**
  - Graphviz: flows and hierarchies.
  - Mermaid: swimlanes, timelines and 2×2 grids. It is rendered to PNG through Chrome, because `rsvg-convert` drops its HTML labels.
  - d2: nested boxes, with an optional hand-drawn look.
  - Typst with CeTZ or fletcher: precise layouts and formulas. Its SVG draws text as paths, so the label check reads its PDF.
  - matplotlib or Vega-Lite: charts from the exact numbers.
- **Why code, not image models.** Code draws labels and numbers exactly, while image-generation models misspell them. The free API tiers tried offered no usable image model either.
- **The cheap writer handles text, not layout.** In the first test (slide 25), the cheap writer placed every label but left the six kinds of input as loose boxes. The vision checker caught it twice; the stronger model's revision fixed it after the guide said a list goes inside one box. Revisions therefore go to the stronger model, and the brief should state the grouping.
- **Fixing render errors.** Repeated compile-fix rounds help less each time (TikZilla, 2026: about 49%, 55% and 59% of failing figures fixed after one, two and three rounds), hence three retries.
- **Checking the picture.** Chart-to-code studies found that code which looks right can still draw the wrong chart, so the check is on the rendered image as well as the text.
- **Width.** A figure sits one column wide in the two-column layout, so the brief asks for no wider than about 1.5:1. Long flows read better top to bottom.

## 18. The look: one theme for the page and the figures

Choosing a look by describing it in words was slow: the user could not see a palette, a typeface and a figure style together until a whole handbook was rebuilt. `knowlib style` opens a picker page instead, and what is chosen there is stored once and used everywhere.

- **The picker** (`templates/style-picker.html`) is one self-contained page: ready-made looks, palettes in groups, three colour inputs, body and heading typefaces, section-heading and table-header styles, and the figure boxes (corners, fill, line weight). A sample page with a heading, text, a figure, a table and a chart updates as the user chooses. It opens with the library's current theme selected.
- **Saving.** The page shows a `knowlib style --apply '...'` command. It writes `handbook.theme` under `handbook:` in the library's config by editing only those lines, so comments and every other setting stay as they were; it keeps a backup and refuses if the file would not read back as intended. Values are checked (colours are hex, names have no quotes or braces) because they go into CSS and Typst.
- **Where the theme goes.**
  - The PDF: rules added after `handbook.style_file`, so the theme wins (colours, typefaces, heading and table variants).
  - Figures a model draws: `handbook.figures` takes its colours and typeface from the theme.
  - Figures specified by hand: `figures/style.typ` is written from the theme (`templates/figure-style.typ`) each time a Typst figure is rendered. A style file someone wrote by hand is left alone.
- **Why the figures follow.** Hand-specified figures use the style's helpers and colour names, never fixed values. Switching Lecture 1 from its hand-written style file to the generated one changed no pixel in the four figures compared.
- **Limit.** A box a figure draws itself, without the `node` helper, keeps its own corner radius unless it uses the style's `corner`.

## 19. Title, date, file name and signature

- **The date.** Each handbook names its lecture and the day it took place. The date is the lecture's `original_date`, which ingestion takes from the recording's metadata.
- **Under the title.** The line reads "Lecture notes · <course> · <date>". The course is `handbook.course`, or the library folder's name when that is not set. `handbook.subtitle` changes "Lecture notes"; `false` removes the line.
- **The PDF's name.** The course, the lecture's label and its date: `Operations Management - Lecture 2 - 2026-11-13.pdf`. The label is the part of the title before its colon (`Lecture 2: Product, Service and Process Design`); a title without a colon is used whole, and the course is left out when the title already names it. The PDF's document title is the full lecture title. An earlier build of the same lecture (`handbook.pdf`, the same name with an older date, or another name with the same date) is removed.
- **The signature.** `handbook.last_page_signature` is written once, small and italic in the footer's grey, in the bottom right corner of the last page, just left of the page number. It is stamped into the finished PDF, because Chrome cannot style only the last page. A list gives several lines, stacked upwards so the last sits on the page number's line, the later ones a little smaller; `last_page_signature_size` sets the size (7.2 pt by default). `byline` (under the title) and `signature` (in every page's footer) remain for libraries that want those.

## 20. Sources: the documents, not the screen recording

Lecture 2's first handbook cited "slide 87" and "slides 94–100", but its decks have 34 and 19 slides. The numbers were the order of the screens kept from the screen recording, which no student can look up. A screen recording is a guide to what was shown and when; where the lecture's own documents are in its folder (decks, handouts, the assignment), they are the source.

- **Matching, on this Mac** (`media/screenmatch.py`). Each kept screen is matched to the page of a PDF in the lecture folder it shows. The browser's PDF viewer shows its page counter ("16 / 19") in every frame; Apple Vision reads it, and a counter whose total is one document's page count names the page (57 of Lecture 2's 100 screens). Otherwise the screen's words decide: the page holding most of them (within 0.03), then the closest overall, so an early build of a slide is not cited as the later build that holds its words too; repeated pages go to the one nearest the last match. A screen between two matches of one document is matched within the pages between them. Screens that show no document (a course website, a video, a file browser) keep their time in class.
- **The lecture file.** A matched screen gets a line under its image: `**From:** deck 2-2, slide 16 · <file> p. 16 (page counter) · [page image](...)`, with the page drawn from the PDF. Ingestion writes it (`video.match_documents`, on by default); `knowlib match-screens <lecture.md>` adds it to a lecture already ingested, without any model call.
- **Names.** A deck is "deck 2-2" from its file's numbering; other documents are named by `labels:` in `session.yaml` (`ProductivityAssignment-Operations-2026.pdf: Productivity assignment`). Landscape pages are slides, portrait ones pages. `labels` is left out of the session's fingerprint, so naming a document does not re-ingest the lecture.
- **The brief.** Each screen shows its document page and that page's complete text: the page is the source, the screen says what was shown and when. Pages the lecture went through that no kept screen captured (scrolled past, or up while another frame was kept) are listed with their text, to cite as the brief names them.
- **Citations.** The writer still cites screens by their number ("(slide 87)", "*Slides 84–87*"), so the checks that find a section's sources keep working. The finish step turns them into the documents and pages ("(deck 2-2, slide 16)", "*Deck 2-2, slides 13–16*"), merges pages of one document, and cites a screen with no document as "shown in class" (with its time when `show_times` is on). Captions and table captions follow. A `[[slide N]]` shows the page drawn from the document, not the screen.
- **Unchanged.** A lecture recorded as audio and aligned to its deck from speech (Lecture 1) already numbers its slides by the deck, and is left as it is.
- **Links** (`handbook/links.py`, `handbook.source_links`, on by default). In `handbook.md` each document citation opens the page it names: "(deck 3, slide 16)" links to `../../Lecture3/<deck>.pdf#page=16`, a path from the handbook's folder, so it works in Obsidian or any Markdown reader that has the library's folder. One page or one run of pages makes the whole citation the link; several runs are linked one by one. Only what is certain is linked: a document the screens were matched to, whose file is there, at a page the file has. Image captions, headings and "shown in class" stay plain, and so do the slide numbers of a lecture aligned to its deck from speech. The links are written last, after the checks, and the PDF is printed from the text without them: it is shared, and a path into the library leads nowhere on another machine. On Lecture 3 this made 69 links, each checked to open an existing page. Not yet tried in Obsidian itself.

