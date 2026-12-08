"""Parse a PDF file with Docling into sections, the same shape the Markdown parser gives.

Docling is a model that looks at each page and labels the pieces: section header, text, list
item, table. It reads tables much better than PyMuPDF, but its labels are not reliable for the
rest, so we correct them with what the file itself tells us:

- Headings: the outline of the PDF (``get_toc()`` of PyMuPDF) lists every heading with its level.
  A piece whose text is one of the next outline entries is that heading, whatever Docling called
  it. A header that is not in the outline is a deeper heading only if it is a single bold line
  (the same rule as the PyMuPDF parser). Docling also marks plain labels such as "Description:"
  as headers: those become text.
- Lists: a list item is a list item. A numbered line that Docling called a header is a numbered
  list item too. A line of text further right than the item above is the rest of that item.
- Tables: Docling gives a grid of cells and marks the header cells.
- Paragraphs: text lines that sit right under each other (no blank line) are one paragraph,
  as in the Markdown. Page footers and footnotes are dropped.

The blocks are nested by heading with the same functions as the PyMuPDF parser, so both parsers
give the same shape. ``location`` holds the ``page`` where Markdown holds the ``line``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from parsing.src.pdf.pymupdf_parser import NUMBERED, clean, is_bold_title, join_lines, join_pieces, nest_blocks, simple

# Pieces Docling finds that are not content.
SKIP_LABELS = {"page_footer", "page_header", "footnote"}

# Lines closer than this (in points) are one paragraph. Inside a paragraph the gap is about 2,
# between two paragraphs it is 8 or more.
TIGHT = 4

# How many outline entries ahead we look when a heading did not come out as one on the way.
LOOK_AHEAD = 3

# Docling and its models are slow to load, so the converter is made on first use only.
_converter = None


def get_converter():
    """The Docling converter (made once). Text is read from the PDF itself, so OCR is off."""
    global _converter
    if _converter is None:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions()
        options.do_ocr = False
        _converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    return _converter


def key(text: str) -> str:
    """Letters and digits only, without a leading number. Docling drops the number of "3. Cautions"."""
    return simple(re.sub(r"^\d+[.)]\s*", "", clean(text)))


def read_table(item) -> dict:
    """A table block from a Docling table: the header cells are marked, the rest are rows."""
    grid = item.data.grid
    rows = [[clean(cell.text) for cell in row] for row in grid]
    # The rows that hold header cells. A header can wrap over several rows; we join them.
    header_rows = [i for i, row in enumerate(grid) if any(cell.column_header for cell in row)]
    count = (max(header_rows) + 1) if header_rows else 1
    header = [clean(" ".join(rows[i][j] for i in range(count))) for j in range(len(rows[0]))]
    return {"type": "table", "header": header, "rows": rows[count:]}


def bold_titles(pdf) -> set[str]:
    """The single bold lines of the PDF that do not end like a sentence, as ``simple`` texts.
    The outline stops at level 3, so deeper headings are only recognised by looking bold."""
    found = set()
    for page in pdf:
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue    # pictures
            text = clean(" ".join("".join(span["text"] for span in line["spans"]) for line in block["lines"]))
            if text and is_bold_title(block, text):
                found.add(simple(text))
    return found


def read_blocks(document, outline: list, bold: set[str]) -> tuple[list[dict], int]:
    """The blocks of a Docling document, in reading order, and how many outline entries were found."""
    blocks: list[dict] = []
    next_heading = 0    # the outline entry we expect next
    for item, _ in document.iterate_items():
        label = str(getattr(item.label, "value", item.label))
        if label in SKIP_LABELS or not item.prov:
            continue
        page, box = item.prov[0].page_no, item.prov[0].bbox
        if label == "table":
            blocks.append({**read_table(item), "page": page})
            continue
        text = clean(item.text)
        if not text:
            continue

        # Is this one of the next entries of the outline? Then it is a heading, whatever Docling called it.
        window = range(next_heading, min(next_heading + LOOK_AHEAD, len(outline)))
        found = next((i for i in window if key(text) == key(outline[i][1])), None)
        if found is not None:
            blocks.append({"type": "heading", "level": outline[found][0], "text": clean(outline[found][1]), "page": page})
            next_heading = found + 1
        # A header outside the outline is a deeper heading only when it is a single bold line.
        elif label in ("section_header", "title") and simple(text) in bold:
            last_level = outline[next_heading - 1][0] if next_heading else 0
            blocks.append({"type": "heading", "level": last_level + 1, "text": text, "page": page})
        # A list item. A numbered line that Docling took for a header is one too (it drops the number).
        elif label == "list_item" or (label == "section_header" and NUMBERED.match(clean(item.orig))):
            ordered = label == "section_header" or bool(getattr(item, "enumerated", False))
            blocks.append({"type": "list", "ordered": ordered, "items": [{"text": text, "x": box.l}], "page": page})
        # Text further right than the list item above is the rest of that item.
        elif (label == "text" and blocks and blocks[-1]["type"] == "list" and page - blocks[-1]["page"] <= 1
              and box.l > blocks[-1]["items"][-1]["x"] + 5):
            last_item = blocks[-1]["items"][-1]
            last_item["text"] = join_lines([last_item["text"], text])
        # A line right under a paragraph (no blank line between) is part of that paragraph.
        elif (blocks and blocks[-1]["type"] == "paragraph" and blocks[-1]["page"] == page
              and abs(blocks[-1]["bottom"] - box.t) <= TIGHT):
            blocks[-1]["text"] = join_lines([blocks[-1]["text"], text])
            blocks[-1]["bottom"] = box.b
        else:
            blocks.append({"type": "paragraph", "text": text, "page": page, "bottom": box.b})

    for block in blocks:
        block.pop("bottom", None)    # only needed while joining lines
    return blocks, next_heading


def parse_pdf_file(path: Path | str) -> tuple[dict, list[str]]:
    """Parse one PDF file into nested sections. Returns (content, outline entries not found in the text)."""
    pdf = pymupdf.open(path)
    outline = pdf.get_toc()    # [[level, title, page], ...]
    document = get_converter().convert(str(path)).document
    blocks, next_heading = read_blocks(document, outline, bold_titles(pdf))
    return nest_blocks(join_pieces(blocks)), [entry[1] for entry in outline[next_heading:]]
