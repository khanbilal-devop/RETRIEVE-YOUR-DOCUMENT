"""Build the chunks of one parsed document.

The rules are written in src/chunking/docs/rules_for_chunking.md. Keep the two in step:
if a rule changes, change the document first, then this file.

Every block starts as its own chunk. Then three merge steps run, in this order:

1. Colon rule: a paragraph or quote ending with ":" takes the block below it.
2. Note rule: a quote, or a paragraph that starts with Note, Disclaimer or Important,
   joins the block above it.
3. Small rule: a chunk under SMALL_CHUNK_WORDS words takes the block below it. If it is
   the last chunk of its section, it joins the block above it instead.

A chunk is saved as a dict:
``{"id", "text", "path", "doc_key", "company", "format", "locations"}``
where ``path`` is one line, the section titles joined with " > ".
A chunk of a PDF also has ``parser`` (pymupdf or docling), and the parser is in its id.

Before any of this, the document is checked. A document that is not a parsed document (a missing
field, an unknown block type, a table row that does not fit its header) raises a ``ValueError``
whose message says what is wrong and where, so a bad file is never chunked into wrong chunks.
"""

from __future__ import annotations

import re

# A chunk with fewer words than this joins the block below it. It is a starting
# value that we tune by testing retrieval.
SMALL_CHUNK_WORDS = 10

# The titles in a path are joined with this, so the path reads like a breadcrumb:
# "Main heading > Sub-heading > Sub-sub-heading". No section title contains ">".
PATH_SEPARATOR = " > "

# A paragraph starting with one of these words is a note.
_NOTE = re.compile(r"^\W*(note|disclaimer|important)\b", re.IGNORECASE)


# The fields every parsed document must have, and the fields each block type must have.
DOCUMENT_FIELDS = ("doc_id", "doc_key", "company", "format", "content")
BLOCK_FIELDS = {
    "paragraph": ("text",),
    "quote": ("text",),
    "code": ("text",),
    "html": ("text",),
    "list": ("ordered", "items"),
    "table": ("header", "rows"),
}


# ---- checking the input -----------------------------------------------------


def _check_section(section: dict, where: str) -> None:
    """Check one section and every section below it. ``where`` names it in error messages."""
    for field in ("title", "blocks", "sections"):
        if field not in section:
            raise ValueError(f"{where}: a section has no '{field}' field")
    here = f"{where} > {section['title']}" if section["title"] else where
    for number, block in enumerate(section["blocks"], start=1):
        _check_block(block, f"{here}, block {number}")
    for child in section["sections"]:
        _check_section(child, here)


def _check_block(block: dict, where: str) -> None:
    """Check that a block has a known type and the fields that type needs."""
    kind = block.get("type")
    if kind not in BLOCK_FIELDS:
        raise ValueError(f"{where}: unknown block type {kind!r} (expected one of {', '.join(BLOCK_FIELDS)})")
    for field in BLOCK_FIELDS[kind] + ("location",):
        if field not in block:
            raise ValueError(f"{where}: the {kind} block has no '{field}' field")
    if kind == "list":
        for item in block["items"]:
            if "text" not in item or "depth" not in item:
                raise ValueError(f"{where}: a list item needs 'text' and 'depth'")
    if kind == "table":
        # A row with more or fewer cells than the header would lose cells when it is written out.
        for row in block["rows"]:
            if len(row) != len(block["header"]):
                raise ValueError(
                    f"{where}: a table row has {len(row)} cells but the header has {len(block['header'])}"
                )


def check_document(doc: dict) -> None:
    """Raise a ValueError with a clear message if ``doc`` is not a parsed document we can chunk."""
    if not isinstance(doc, dict):
        raise ValueError(f"a parsed document must be a JSON object, not {type(doc).__name__}")
    missing = [field for field in DOCUMENT_FIELDS if field not in doc]
    if missing:
        raise ValueError(f"the parsed document has no {', '.join(repr(m) for m in missing)} field")
    _check_section(doc["content"], doc["company"] + "/" + str(doc["doc_key"][0] if doc["doc_key"] else "?"))


# ---- small questions about a block -----------------------------------------


def _words(block: dict) -> int:
    """Words in a block's content (not counting the dashes and labels we add when writing the text)."""
    if block["type"] == "list":
        return sum(len(item["text"].split()) for item in block["items"])
    if block["type"] == "table":
        return sum(len(cell.split()) for cell in block["header"] + [c for row in block["rows"] for c in row])
    return len(block.get("text", "").split())


def _is_colon(block: dict) -> bool:
    """A paragraph or quote that ends with a colon introduces what comes next."""
    return block["type"] in ("paragraph", "quote") and block["text"].rstrip().endswith(":")


def _is_note(block: dict) -> bool:
    """A quote, or a full-sentence paragraph that starts with Note, Disclaimer or Important."""
    # Anything ending with a colon is a label, and the colon rule handles it.
    if _is_colon(block):
        return False
    if block["type"] == "quote":
        return True
    return block["type"] == "paragraph" and bool(_NOTE.match(block["text"]))


# ---- step 0: list every block in reading order ------------------------------


def _flatten(section: dict, path: list[str], entries: list[dict]) -> list[dict]:
    """List every block in reading order, with its path and the section it sits in."""
    # The path is the titles of the sections above. A section with no title adds nothing.
    here = path + [section["title"]] if section["title"] else path
    for index, block in enumerate(section["blocks"]):
        entries.append(
            {
                "block": block,
                "path": here,
                "section": id(section),  # blocks with the same value sit in the same section
                "untitled": section["title"] is None,
                "first": index == 0,  # the first block of its section
            }
        )
    for child in section["sections"]:
        _flatten(child, here, entries)
    return entries


# ---- the three merge steps --------------------------------------------------
# A chunk is a list of entries (see _flatten). Merging joins neighbouring chunks.


def _merge_colon(chunks: list[list[dict]]) -> list[list[dict]]:
    """Step 1: a colon paragraph takes the one block below it, in the same section, and stops."""
    merged = []
    index = 0
    while index < len(chunks):
        current = chunks[index]
        index += 1
        last = current[-1]
        if _is_colon(last["block"]) and index < len(chunks) and chunks[index][0]["section"] == last["section"]:
            current = current + chunks[index]
            index += 1  # one block only: the merged chunk is not checked again
        merged.append(current)
    return merged


def _joins_above(above: dict, entry: dict) -> bool:
    """True if a note may join the block above it."""
    if above["section"] == entry["section"]:
        return True
    # Across a section, only a quote that starts an untitled section (after a --- divider).
    return entry["block"]["type"] == "quote" and entry["first"] and entry["untitled"]


def _merge_notes(chunks: list[list[dict]]) -> list[list[dict]]:
    """Step 2: a note or quote joins the chunk above it. A chunk takes at most one."""
    merged = []
    took_a_note = False  # whether the last chunk in `merged` already took one
    for chunk in chunks:
        first = chunk[0]
        if merged and not took_a_note and _is_note(first["block"]) and _joins_above(merged[-1][-1], first):
            merged[-1] = merged[-1] + chunk
            took_a_note = True
        else:
            merged.append(chunk)
            took_a_note = False
    return merged


def _is_small(chunk: list[dict]) -> bool:
    """True if the chunk has fewer than SMALL_CHUNK_WORDS words."""
    return sum(_words(entry["block"]) for entry in chunk) < SMALL_CHUNK_WORDS


def _merge_small(chunks: list[list[dict]]) -> list[list[dict]]:
    """Step 3: a small chunk takes the next chunk in its section, until it is big enough.

    If nothing is below it in its section, it joins the chunk above it in the same section.
    A small chunk that is alone in its section stays alone.
    """
    merged = []
    index = 0
    while index < len(chunks):
        current = chunks[index]
        index += 1
        while _is_small(current) and index < len(chunks) and chunks[index][0]["section"] == current[-1]["section"]:
            current = current + chunks[index]
            index += 1
        # Still small, and it is the last chunk of its section: join the chunk above.
        if _is_small(current) and merged and merged[-1][-1]["section"] == current[0]["section"]:
            merged[-1] = merged[-1] + current
        else:
            merged.append(current)
    return merged


# ---- writing the text of a chunk --------------------------------------------


def _render_list(block: dict) -> str:
    """One item per line with a dash. Numbered lists get their numbers back."""
    lines = []
    number = 0
    for item in block["items"]:
        parts = [part.strip() for part in item["text"].split("\n") if part.strip()]
        if not parts:
            continue  # an empty item has nothing to write
        indent = "  " * item["depth"]
        if block["ordered"] and item["depth"] == 0:
            number += 1
            marker = f"{number}."
        else:
            marker = "-"
        lines.append(f"{indent}{marker} {parts[0]}")
        # A line break inside an item: the lines after the first become sub-points.
        lines += [f"{indent}  - {part}" for part in parts[1:]]
    return "\n".join(lines)


def _render_table(block: dict) -> str:
    """One line per row, starting with a dash: "Label: value | Label: value". Empty cells stay empty."""
    lines = []
    for row in block["rows"]:
        # A line break inside a cell would split the row over two lines, so write it as " / ".
        pairs = [f"{label}: {value.replace(chr(10), ' / ')}" for label, value in zip(block["header"], row)]
        lines.append("- " + " | ".join(pairs))
    return "\n".join(lines)


def _render(block: dict) -> str:
    """The text of one block."""
    if block["type"] == "list":
        return _render_list(block)
    if block["type"] == "table":
        return _render_table(block)
    return block["text"].rstrip("\n")  # paragraph, quote, code and html are written as they are


# ---- the one function the rest of the project uses ---------------------------


def build_chunks(doc: dict) -> list[dict]:
    """Build the chunks of one parsed document, in reading order."""
    check_document(doc)  # a bad document stops here with a clear message
    entries = _flatten(doc["content"], [], [])
    chunks = [[entry] for entry in entries]  # to start, one block is one chunk
    chunks = _merge_colon(chunks)
    chunks = _merge_notes(chunks)
    chunks = _merge_small(chunks)

    # A PDF is parsed by two parsers, and both keep the doc_id of the file. The parser goes into
    # the id so the chunks of the two never share an id. Other formats have one parser and keep
    # their ids as they were.
    parser = doc.get("parser")
    prefix = f"{doc['doc_id']}_{parser}" if parser else doc["doc_id"]

    built = []
    for number, chunk in enumerate(chunks, start=1):
        record = {
            "id": f"{prefix}_{number}",
            "text": "\n".join(_render(entry["block"]) for entry in chunk),
            "path": PATH_SEPARATOR.join(chunk[0]["path"]),  # the path of the first block, on one line
            "doc_key": doc["doc_key"],
            "company": doc["company"],
            "format": doc["format"],
            "locations": [entry["block"]["location"] for entry in chunk],
        }
        if parser:
            record["parser"] = parser
        built.append(record)
    return built
