"""Parse a PDF file with PyMuPDF into sections, the same shape the Markdown parser gives.

A PDF has no headings, lists or tables as such, only text at positions on a page. So we read
the clues the file leaves:

- Headings: the PDFs of this dataset carry an outline (the bookmarks of the file, from
  ``doc.get_toc()``) that lists every heading with its level. We walk the text of the pages in
  reading order and, when a block of text is the next outline entry, it is that heading.
- Lists: a line that starts with a bullet mark ("•" for the first level, "–" for the second)
  or with a number and a dot ("1.") starts a list item. A line that follows it, without a mark,
  and sits further to the right than the mark, is the same item continued.
- Tables: PyMuPDF finds them (``page.find_tables()``). A header that wraps over two lines
  comes back as two rows, so we join the first rows until none has an empty cell. A table that goes
  on over a page break, with its header again at the top of the next page, is joined into one.
- Paragraphs: every other block of text. Its lines are joined into one line of text.

Blocks come back in reading order: ``{"type", "page", ...}`` with the same fields as the
Markdown parser (``heading``, ``paragraph``, ``list``, ``table``). ``parse_pdf_file`` nests them
by heading into ``{"title", "level", "location", "blocks", "sections"}``. The one difference from
Markdown: ``location`` holds the ``page`` the block starts on, where Markdown holds the ``line``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

# Marks the PDF font cannot map to a character, and ligatures PyMuPDF leaves as one character.
# U+FFFF is how this dataset's PDFs store the rupee sign.
REPLACE = {"\uffff": "₹", "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}

# The marks that start a bullet item.
BULLET_MARKS = "•–"

# How far a nested list item sits to the right of its parent, in points (the PDFs use about 22).
INDENT_STEP = 20

# A numbered item starts like "1. " or "2) ".
NUMBERED = re.compile(r"^\d+[.)]\s+")


def clean(text: str) -> str:
    """Fix the odd characters and squeeze runs of spaces."""
    for old, new in REPLACE.items():
        text = text.replace(old, new)
    return re.sub(r"[ \t]+", " ", text).strip()


def simple(text: str) -> str:
    """Lower-case letters and digits only. Used to compare a block with an outline title."""
    return re.sub(r"[^a-z0-9]+", "", clean(text).lower())


def read_lines(block: dict) -> list[dict]:
    """The lines of a PyMuPDF text block: their text and how far from the left they start."""
    lines = []
    for line in block["lines"]:
        text = clean("".join(span["text"] for span in line["spans"]))
        if text:
            lines.append({"text": text, "x": line["bbox"][0]})
    return lines


def join_lines(lines: list[str]) -> str:
    """Join the lines of one paragraph.

    A word split at the end of a line ("busi-" "nesses") is closed up. A hyphen before a capital
    letter or a digit ("Mon-" "Sun") is a real one: it stays, with no space after it."""
    text = ""
    for line in lines:
        if text.endswith("-") and line[:1].islower():
            text = text[:-1] + line
        elif text.endswith("-") and line[:1].isalnum():
            text = text + line
        elif text:
            text = text + " " + line
        else:
            text = line
    return text


def read_items(lines: list[dict]) -> list[dict]:
    """Split the lines of a block into paragraphs and list items, in the order they appear.
    Each piece is ``{"type": "paragraph", "text"}`` or ``{"type": "list", "ordered", "items"}``,
    with one item per list piece. ``join_pieces`` later joins the pieces of one list."""
    pieces = []
    paragraph = []   # lines of the paragraph being collected
    item = None      # the list item being collected
    for line in lines:
        text = line["text"]
        mark = text[0]
        numbered = NUMBERED.match(text)
        if mark in BULLET_MARKS or numbered:
            # A new list item: close the paragraph that came before it.
            if paragraph:
                pieces.append({"type": "paragraph", "text": join_lines(paragraph)})
                paragraph = []
            if numbered:
                item = {"text": [text[numbered.end():]], "x": line["x"], "ordered": True}
            else:
                item = {"text": [text[1:].strip()], "x": line["x"], "ordered": False}
            pieces.append({"type": "list", "ordered": item["ordered"], "items": [item]})
        elif item is not None and line["x"] > item["x"] + 3:
            # Further right than the mark: the same item, on a second line.
            item["text"].append(text)
        else:
            item = None
            paragraph.append(text)
    if paragraph:
        pieces.append({"type": "paragraph", "text": join_lines(paragraph)})
    # Turn the collected lines of each item into its text.
    for piece in pieces:
        if piece["type"] == "list":
            piece["items"] = [{"text": join_lines(i["text"]), "x": i["x"]} for i in piece["items"]]
    return pieces


def read_table(table) -> dict:
    """A table block from a PyMuPDF table."""
    rows = []
    for row in table.extract():
        cells = [join_lines([clean(part) for part in (cell or "").split("\n") if part.strip()]) for cell in row]
        if any(cells):
            rows.append(cells)
    # A header that wraps over two lines comes back as two rows. Join rows from the top until none has an empty cell.
    while len(rows) > 2 and "" in rows[0]:
        joined = [clean(a + " " + b) for a, b in zip(rows[0], rows[1])]
        rows = [joined] + rows[2:]
    # A cell that wraps over several lines can come back as extra rows with an empty first cell.
    # Such a row is the rest of the row above it: join it to that row.
    body = []
    for row in rows[1:]:
        if body and row[0] == "":
            body[-1] = [clean(a + " " + b) for a, b in zip(body[-1], row)]
        else:
            body.append(row)
    return {"type": "table", "header": rows[0], "rows": body}


def is_bold_title(block: dict, text: str) -> bool:
    """A single bold line that does not end like a sentence. The outline stops at level 3, so deeper
    headings (the ``####`` of the Markdown) are only recognised by looking bold."""
    if len(block["lines"]) != 1 or text[0] in BULLET_MARKS or text[-1] in ".!?":
        return False
    spans = [span for line in block["lines"] for span in line["spans"] if span["text"].strip()]
    return all(span["flags"] & 16 for span in spans)


def read_page(page, outline: list, next_heading: int) -> tuple[list[dict], int]:
    """The blocks of one page, in reading order. ``next_heading`` is the outline entry we expect next."""
    tables = [t for t in page.find_tables().tables if t.col_count >= 2]
    items = []   # (top of the thing on the page, kind, what it is)
    for table in tables:
        items.append((table.bbox[1], "table", table))
    for block in page.get_text("dict", sort=True)["blocks"]:
        if block["type"] != 0:
            continue    # pictures
        x0, y0, x1, y1 = block["bbox"]
        # Text inside a table is already in the table.
        centre_x, centre_y = (x0 + x1) / 2, (y0 + y1) / 2
        if any(t.bbox[0] <= centre_x <= t.bbox[2] and t.bbox[1] <= centre_y <= t.bbox[3] for t in tables):
            continue
        items.append((y0, "text", block))
    items.sort(key=lambda item: item[0])

    blocks = []
    for top, kind, thing in items:
        if kind == "table":
            blocks.append({**read_table(thing), "page": page.number + 1})
            continue
        lines = read_lines(thing)
        if not lines:
            continue
        text = join_lines([line["text"] for line in lines])
        # A page number alone at the bottom of the page is not content.
        if text.isdigit() and top > page.rect.height * 0.85:
            continue
        # Is this block the next heading of the outline?
        if next_heading < len(outline) and simple(text) == simple(outline[next_heading][1]):
            level, title, _ = outline[next_heading]
            blocks.append({"type": "heading", "level": level, "text": clean(title), "page": page.number + 1})
            next_heading += 1
            continue
        # A bold line outside the outline is a heading one level below the last outline heading.
        if is_bold_title(thing, text):
            last_level = outline[next_heading - 1][0] if next_heading > 0 else 0
            blocks.append({"type": "heading", "level": last_level + 1, "text": text, "page": page.number + 1})
            continue
        for piece in read_items(lines):
            blocks.append({**piece, "page": page.number + 1})
    return blocks, next_heading


def join_pieces(blocks: list[dict]) -> list[dict]:
    """Join list pieces that follow each other into one list, and a paragraph that continues on the next page."""
    joined = []
    for block in blocks:
        last = joined[-1] if joined else None
        if (last and block["type"] == "table" and last["type"] == "table" and block["page"] == last["page"] + 1
                and block["header"] == last["header"]):
            last["rows"] = last["rows"] + block["rows"]
            last["page"] = block["page"]
        elif (last and block["type"] == "list" and last["type"] == "list"
              and (block["ordered"] == last["ordered"]
                   or block["items"][0]["x"] > min(item["x"] for item in last["items"]) + INDENT_STEP / 2)):
            last["items"] = last["items"] + block["items"]
        elif (last and block["type"] == "paragraph" and last["type"] == "paragraph"
              and block["page"] == last["page"] + 1 and last["text"][-1] not in ".!?:;)\""
              and block["text"][:1].islower()):
            last["text"] = join_lines([last["text"], block["text"]])
        else:
            joined.append(block)
    for block in joined:
        if block["type"] == "list":
            left = min(item["x"] for item in block["items"])
            block["items"] = [{"text": item["text"], "depth": round((item["x"] - left) / INDENT_STEP)} for item in block["items"]]
    return joined


def location(page: int, parent_title) -> dict:
    """Where something sits: its page, and the heading right above it if there is one."""
    result = {"page": page}
    if parent_title is not None:
        result["heading"] = parent_title
    return result


def nest_blocks(blocks: list[dict]) -> dict:
    """Group the flat list of blocks into sections, one per heading."""
    root = {"title": None, "level": 0, "location": None, "blocks": [], "sections": []}
    open_sections = [root]    # the top section, then one per heading level we are inside
    for block in blocks:
        if block["type"] == "heading":
            # Close every open section at the same level or deeper. What is left on top is the parent.
            while open_sections[-1]["level"] >= block["level"]:
                open_sections.pop()
            parent = open_sections[-1]
            section = {"title": block["text"], "level": block["level"],
                       "location": location(block["page"], parent["title"]), "blocks": [], "sections": []}
            parent["sections"].append(section)
            open_sections.append(section)
        else:
            current = open_sections[-1]
            fields = {k: v for k, v in block.items() if k not in ("type", "page")}
            current["blocks"].append({"type": block["type"], "location": location(block["page"], current["title"]), **fields})
    return root


def parse_pdf_file(path: Path | str) -> tuple[dict, list[str]]:
    """Parse one PDF file. Returns its nested sections, and the outline entries that were not found
    in the text (there should be none)."""
    document = pymupdf.open(path)
    outline = document.get_toc()    # [[level, title, page], ...]
    blocks = []
    next_heading = 0
    for page in document:
        page_blocks, next_heading = read_page(page, outline, next_heading)
        blocks.extend(page_blocks)
    missed = [entry[1] for entry in outline[next_heading:]]
    return nest_blocks(join_pieces(blocks)), missed
