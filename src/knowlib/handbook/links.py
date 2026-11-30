"""Links from a finished handbook's citations to the documents they name.

"(deck 3, slide 16)" becomes a link to page 16 of the deck's PDF, as a path relative to the handbook's
folder, so it opens in Obsidian or any Markdown reader that has the library's folder. Only handbook.md
carries the links. The PDF is printed from the text without them: it is shared, and a path into the
library leads nowhere on another machine.

A wrong link is worse than none, so only what is certain is linked: a document the lecture's screens
were matched to, whose file is there, at a page the file has.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import quote

RUN = r"\d+(?![\d:])(?:–\d+(?![\d:]))?"                 # 16, 13–16; never the start of a time (14:32)
LABEL = re.compile(r"^(?P<label>.+), (?:slide|page)s? \d+$")
# left as they are: images (a link cannot sit in alt text), links already there, code and HTML
KEEP = re.compile(r"(!?\[[^\]\n]*\]\([^)\n]*\)|`[^`\n]*`|<[^>\n]+>)")
ENDS = ")];*.|"                                          # what may follow a list of pages


def documents(slides, folders: list[Path], out: Path) -> dict[str, tuple[str, int]]:
    """{label in lower case: (link to the file from the handbook's folder, its page count)} for every
    document the lecture's screens were matched to and whose file is in one of the folders."""
    import pymupdf
    found: dict[str, tuple[str, int]] = {}
    for s in slides:
        m = LABEL.match(s.cite or "")
        if not (m and s.document) or m["label"].lower() in found:
            continue
        for folder in folders:
            pdf = Path(folder) / s.document
            if not pdf.exists():
                continue
            try:
                with pymupdf.open(pdf) as doc:
                    pages = doc.page_count
            except Exception:  # noqa: BLE001 - a file that cannot be opened is not linked
                break
            rel = Path(os.path.relpath(pdf.resolve(), Path(out).resolve())).as_posix()
            found[m["label"].lower()] = (quote(rel), pages)
            break
    return found


def link_sources(text: str, docs: dict[str, tuple[str, int]]) -> tuple[str, int]:
    """(the text with its document citations linked, how many links). One page or one run of pages
    makes the whole citation the link; several runs are linked one by one ("deck 3, slides 16, 18")."""
    if not docs:
        return text, 0
    labels = "|".join(re.escape(label) for label in sorted(docs, key=len, reverse=True))
    cite = re.compile(rf"(?<![\w-])(?P<label>{labels}), (?P<unit>slide|page)s? (?P<first>{RUN})", re.I)
    more = re.compile(rf", ({RUN})")
    made = 0

    def linked(part: str) -> str:
        nonlocal made
        out, at = [], 0
        for m in cite.finditer(part):
            if m.start() < at:
                continue
            target, pages = docs[m["label"].lower()]
            runs, end = [m["first"]], m.end()
            while (n := more.match(part, end)):
                runs.append(n[1])
                end = n.end()
            # "slide 27, 3 machines": a number that words follow is not a page, so only the first run counts
            if len(runs) > 1 and part[end:end + 1] not in ENDS and part[end:].strip():
                runs, end = runs[:1], m.end()
            starts = [int(r.split("–")[0]) for r in runs]
            lasts = [int(r.split("–")[-1]) for r in runs]
            if not all(1 <= a <= b <= pages for a, b in zip(starts, lasts)):
                continue                                   # a page the file does not have: no link
            out.append(part[at:m.start()])
            if len(runs) == 1:
                out.append(f"[{part[m.start():end]}]({target}#page={starts[0]})")
            else:
                out.append(part[m.start():m.start("first")]
                           + ", ".join(f"[{r}]({target}#page={a})" for r, a in zip(runs, starts)))
            made += len(runs)
            at = end
        out.append(part[at:])
        return "".join(out)

    lines, fenced = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and not line.startswith("#"):      # a link in a heading changes its anchor
            line = "".join(p if i % 2 else linked(p) for i, p in enumerate(KEEP.split(line)))
        lines.append(line)
    return "\n".join(lines), made
