"""Parse a DOCX file into sections, the same shape the Markdown parser gives.

A DOCX file keeps its structure as Word styles, so there is nothing to guess (unlike a PDF):

- Headings: the paragraph style "Heading 1", "Heading 2" ... gives the heading and its level.
- Lists: a paragraph with numbering properties is a list item. The level of the numbering is the
  depth of the item, and the number format tells a bullet list from a numbered one. Word's own
  styles "List Bullet" and "List Number" (and "List Bullet 2" ...) are read too.
- Tables: a Word table. The first row is the header, the other rows are the rows.
- Quotes: the style "Block Text".
- Paragraphs: every other paragraph that has text. An empty paragraph is only a gap: it ends a list.
- Links keep their address, as in the Markdown parser: ``text (address)``.

Blocks are ``{"type", "position", ...}`` with the same fields as the Markdown parser (``heading``,
``paragraph``, ``list``, ``table``, ``quote``). ``parse_docx_file`` nests them by heading into
``{"title", "level", "location", "blocks", "sections"}``. A DOCX file has no lines or pages, so
``location`` holds the ``position``: the number of the element in the body of the file.
"""

from __future__ import annotations

import re
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

# The namespace of the XML tags of a Word file.
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Word's built-in list styles: "List Bullet", "List Number 2" ... (the number at the end is the depth).
LIST_STYLE = re.compile(r"^List (Bullet|Number)(?: (\d))?$")


def clean(text: str) -> str:
    """Squeeze runs of spaces (a non-breaking space counts as a space) and strip the ends."""
    return re.sub(r"[ \t ]+", " ", text).strip()


def paragraph_text(paragraph) -> str:
    """The text of a paragraph. A link keeps its address: ``text (address)``."""
    parts = []
    for piece in paragraph.iter_inner_content():    # runs and links, in order
        if hasattr(piece, "url"):
            parts.append(piece.text + (f" ({piece.url})" if piece.url else ""))
        else:
            parts.append(piece.text)
    return "".join(parts)


def list_formats(document) -> dict:
    """The number format of each list level, as ``{(numId, level): format}``. A bullet list has the format "bullet"."""
    formats = {}
    if document.part.numbering_part is None:
        return formats    # a file with no lists
    numbering = document.part.numbering_part.element
    abstract = {a.get(W + "abstractNumId"): a for a in numbering.findall(W + "abstractNum")}
    for num in numbering.findall(W + "num"):
        definition = abstract[num.find(W + "abstractNumId").get(W + "val")]
        for level in definition.findall(W + "lvl"):
            formats[(num.get(W + "numId"), level.get(W + "ilvl"))] = level.find(W + "numFmt").get(W + "val")
    return formats


def read_table(table) -> dict:
    """A table block. The first row is the header."""
    rows = [[clean(" ".join(paragraph_text(p) for p in cell.paragraphs)) for cell in row.cells] for row in table.rows]
    return {"type": "table", "header": rows[0], "rows": rows[1:]}


def read_list_item(paragraph, text: str, position: int, formats: dict) -> dict | None:
    """A list block with one item if the paragraph is a list item, else None."""
    numbering = paragraph._p.find(W + "pPr/" + W + "numPr")
    if numbering is not None:
        level = numbering.find(W + "ilvl").get(W + "val")
        number_id = numbering.find(W + "numId").get(W + "val")
        ordered = formats.get((number_id, level), "bullet") != "bullet"
        depth = int(level)
    else:
        found = LIST_STYLE.match(paragraph.style.name)
        if not found:
            return None
        number_id, ordered, depth = found.group(1), found.group(1) == "Number", int(found.group(2) or 1) - 1
    return {"type": "list", "ordered": ordered, "list_id": number_id, "items": [{"text": text, "depth": depth}],
            "position": position}


def read_blocks(document) -> list[dict]:
    """The blocks of the document, in reading order."""
    formats = list_formats(document)
    blocks = []
    # The body holds paragraphs and tables in the order of the page. We number them from 1.
    for position, element in enumerate(document.element.body.iterchildren(), start=1):
        if element.tag == W + "tbl":
            blocks.append({**read_table(Table(element, document)), "position": position})
        elif element.tag == W + "p":
            paragraph = Paragraph(element, document)
            text = clean(paragraph_text(paragraph))
            if not text:
                blocks.append({"type": "gap"})    # an empty paragraph: it ends a list, nothing more
                continue
            style = paragraph.style.name
            item = read_list_item(paragraph, text, position, formats)
            if style.startswith("Heading ") and style.split()[-1].isdigit():
                blocks.append({"type": "heading", "level": int(style.split()[-1]), "text": text, "position": position})
            elif item is not None:
                blocks.append(item)
            elif style == "Block Text":
                blocks.append({"type": "quote", "text": text, "position": position})
            else:
                blocks.append({"type": "paragraph", "text": text, "position": position})
    return blocks


def join_lists(blocks: list[dict]) -> list[dict]:
    """Join list items that follow each other into one list. A deeper item belongs to the list above it."""
    joined = []
    for block in blocks:
        last = joined[-1] if joined else None
        if (last and block["type"] == "list" and last["type"] == "list"
                and (block["list_id"] == last["list_id"] or block["items"][0]["depth"] > 0)):
            last["items"] = last["items"] + block["items"]
        else:
            joined.append(block)
    # The gaps and the list ids were only needed for joining.
    joined = [block for block in joined if block["type"] != "gap"]
    for block in joined:
        block.pop("list_id", None)
    return joined


def location(position: int, parent_title) -> dict:
    """Where something sits: its position in the file, and the heading right above it if there is one."""
    result = {"position": position}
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
                       "location": location(block["position"], parent["title"]), "blocks": [], "sections": []}
            parent["sections"].append(section)
            open_sections.append(section)
        else:
            current = open_sections[-1]
            fields = {k: v for k, v in block.items() if k not in ("type", "position")}
            current["blocks"].append(
                {"type": block["type"], "location": location(block["position"], current["title"]), **fields})
    return root


def parse_docx_file(path: Path | str) -> dict:
    """Parse one DOCX file into nested sections."""
    return nest_blocks(join_lists(read_blocks(docx.Document(str(path)))))
