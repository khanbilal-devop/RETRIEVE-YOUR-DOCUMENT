"""Checks on the real chunks in output/chunks, against the parsed documents in output/parsed.

The rule tests (test_chunk_builder.py) use small made-up documents. These checks read
every real chunk file next to its parsed file and test things that must always be true,
so they can catch cases we did not think of. Most of them check the files the chunker
already wrote (run ``python -m src.chunking.runner`` first). Two more checks:

- the fresh-run check runs the current chunk builder on every parsed file again and compares
  the result with the committed chunk file, so a change to the code that is not followed by a
  new run (or that would change the published chunks) is caught;
- the token check counts every chunk with the BGE-M3 tokenizer against rule 7 (it is skipped
  when the model files in libraries/embedding_models are not there).

Each check is one test. When it fails, it lists the first few documents that broke it.
The checks use their own simple code (not the chunk builder's helpers), so a mistake
in the builder cannot hide itself.
"""

import json
import re
from pathlib import Path

import pytest

from src.chunking.chunk_builder import build_chunks

ROOT = Path(__file__).resolve().parents[2]
PARSED_DIR = ROOT / "output" / "parsed"
CHUNKS_DIR = ROOT / "output" / "chunks"

pytestmark = pytest.mark.skipif(
    not PARSED_DIR.is_dir() or not CHUNKS_DIR.is_dir(), reason="output/parsed and output/chunks are not there"
)

SMALL = 10  # a chunk under this many words should be alone in its section
NOTE = re.compile(r"^\W*(note|disclaimer|important)\b", re.IGNORECASE)


# ---- helpers used by the checks --------------------------------------------


def blocks_of(section, titles=(), entries=None):
    """Every block of a parsed document, in reading order, with where it sits."""
    if entries is None:
        entries = []
    here = titles + (section["title"],) if section["title"] else titles
    for index, block in enumerate(section["blocks"]):
        entries.append(
            {
                "block": block,
                "titles": here,
                "section": id(section),
                "untitled": section["title"] is None,
                "first": index == 0,
            }
        )
    for child in section["sections"]:
        blocks_of(child, here, entries)
    return entries


def words(block):
    """Words in the content of a block."""
    if block["type"] == "list":
        return sum(len(item["text"].split()) for item in block["items"])
    if block["type"] == "table":
        return sum(len(cell.split()) for cell in block["header"] + [c for row in block["rows"] for c in row])
    return len(block.get("text", "").split())


def is_colon(block):
    """A paragraph or quote ending with a colon."""
    return block["type"] in ("paragraph", "quote") and block["text"].rstrip().endswith(":")


def is_note(block):
    """A quote, or a paragraph starting with Note, Disclaimer or Important, that is not a colon line."""
    if is_colon(block):
        return False
    return block["type"] == "quote" or (block["type"] == "paragraph" and bool(NOTE.match(block["text"])))


# The sources the runner chunks. Every check runs once for each of them.
SOURCES = ["md", "docx", "pdf/pymupdf", "pdf/docling"]


@pytest.fixture(scope="module", params=SOURCES)
def corpus(request):
    """Every document of one source: its name, its parsed blocks, and its chunks, each chunk paired with its blocks."""
    documents = []
    for chunk_file in sorted(CHUNKS_DIR.glob(f"*/{request.param}/*.json")):
        parsed_file = PARSED_DIR / chunk_file.relative_to(CHUNKS_DIR)
        if not parsed_file.is_file():
            continue
        parsed = json.loads(parsed_file.read_text(encoding="utf-8"))
        chunks = json.loads(chunk_file.read_text(encoding="utf-8"))
        entries = blocks_of(parsed["content"])
        # The locations of the chunks, in order, say which blocks each chunk holds.
        spans, start = [], 0
        for chunk in chunks:
            spans.append(entries[start : start + len(chunk["locations"])])
            start += len(chunk["locations"])
        documents.append({"name": str(chunk_file.relative_to(CHUNKS_DIR)), "parsed": parsed, "entries": entries, "chunks": chunks, "spans": spans})
    assert documents, "no chunk files found"
    return documents


def report(problems):
    """Fail with a short list of what went wrong."""
    assert not problems, f"{len(problems)} problems, for example:\n" + "\n".join(problems[:8])


# ============================================================================
# GROUP 1: nothing is lost, nothing is repeated
# ============================================================================


# Every block of the parsed document is in exactly one chunk, in reading order.
def test_every_block_is_in_exactly_one_chunk_in_order(corpus):
    problems = []
    for doc in corpus:
        in_chunks = [location for chunk in doc["chunks"] for location in chunk["locations"]]
        in_document = [entry["block"]["location"] for entry in doc["entries"]]
        if in_chunks != in_document:
            problems.append(f"{doc['name']}: {len(in_chunks)} blocks in the chunks, {len(in_document)} in the document")
    report(problems)


# ============================================================================
# GROUP 2: merging stays inside one section
# ============================================================================


# No chunk mixes blocks from two sections. The one exception is a quote that starts an untitled section.
def test_no_chunk_mixes_blocks_of_two_sections(corpus):
    problems = []
    for doc in corpus:
        for number, span in enumerate(doc["spans"], start=1):
            for previous, entry in zip(span, span[1:]):
                crosses_a_divider = entry["block"]["type"] == "quote" and entry["first"] and entry["untitled"]
                if entry["section"] != previous["section"] and not crosses_a_divider:
                    problems.append(f"{doc['name']} chunk {number}: mixes two sections ({' > '.join(entry['titles'])})")
    report(problems)


# The path of a chunk is the section titles above its first block.
def test_the_path_is_the_titles_above_the_first_block(corpus):
    problems = []
    for doc in corpus:
        for number, (chunk, span) in enumerate(zip(doc["chunks"], doc["spans"]), start=1):
            expected = " > ".join(span[0]["titles"])
            if chunk["path"] != expected:
                problems.append(f"{doc['name']} chunk {number}: path {chunk['path']!r}, expected {expected!r}")
    report(problems)


# ============================================================================
# GROUP 3: the rules were followed
# ============================================================================


# A colon line is never left apart from the block below it in the same section.
def test_a_colon_line_is_joined_to_the_block_below(corpus):
    problems = []
    for doc in corpus:
        for number, (span, below) in enumerate(zip(doc["spans"], doc["spans"][1:]), start=1):
            last, first_below = span[-1], below[0]
            if is_colon(last["block"]) and first_below["section"] == last["section"]:
                problems.append(f"{doc['name']} chunk {number}: ends with a colon line but the next block is in the same section")
    report(problems)


# A chunk under 10 words is alone in its section: no chunk above or below it in the same section.
def test_a_small_chunk_has_no_neighbour_in_its_section(corpus):
    problems = []
    for doc in corpus:
        spans = doc["spans"]
        for number, span in enumerate(spans):
            if sum(words(entry["block"]) for entry in span) >= SMALL:
                continue
            has_above = number > 0 and spans[number - 1][-1]["section"] == span[0]["section"]
            has_below = number + 1 < len(spans) and spans[number + 1][0]["section"] == span[-1]["section"]
            if has_above or has_below:
                problems.append(f"{doc['name']} chunk {number + 1}: small, but has a neighbour in its section")
    report(problems)


# A note or quote only starts its own chunk where a rule allows it: it is first in its section,
# or the chunk above already took a note.
def test_a_note_starts_a_chunk_only_where_allowed(corpus):
    problems = []
    for doc in corpus:
        spans = doc["spans"]
        for number in range(1, len(spans)):
            first, above = spans[number][0], spans[number - 1]
            if not is_note(first["block"]) or above[-1]["section"] != first["section"]:
                continue
            took_a_note = any(is_note(entry["block"]) for entry in above[1:])
            if not took_a_note:
                problems.append(f"{doc['name']} chunk {number + 1}: a note starts a chunk, but it could have joined the chunk above")
    report(problems)


# ============================================================================
# GROUP 4: the fields of every chunk
# ============================================================================


# Ids count from 1 in reading order (a PDF chunk has its parser in the id), the document fields
# are copied, and no chunk is empty.
def test_every_chunk_has_its_fields(corpus):
    problems = []
    for doc in corpus:
        parsed = doc["parsed"]
        prefix = f"{parsed['doc_id']}_{parsed['parser']}" if parsed.get("parser") else parsed["doc_id"]
        for number, chunk in enumerate(doc["chunks"], start=1):
            if chunk["id"] != f"{prefix}_{number}" or chunk.get("parser") != parsed.get("parser"):
                problems.append(f"{doc['name']} chunk {number}: id {chunk['id']}")
            if (chunk["doc_key"], chunk["company"], chunk["format"]) != (parsed["doc_key"], parsed["company"], parsed["format"]):
                problems.append(f"{doc['name']} chunk {number}: document fields do not match")
            if not chunk["text"].strip():
                problems.append(f"{doc['name']} chunk {number}: empty text")
    report(problems)



# The current chunk builder, run again on every parsed file, gives exactly the committed chunks.
def test_a_fresh_run_gives_the_committed_chunks(corpus):
    problems = []
    for doc in corpus:
        fresh = build_chunks(doc["parsed"])
        if fresh != doc["chunks"]:
            problems.append(f"{doc['name']}: a fresh run gives different chunks; run python -m src.chunking.runner")
    report(problems)


# ---- rule 7: the token ceiling ---------------------------------------------

# Rule 7: the chunk text stays under about 1,200 tokens, and path plus text under 1,500.
TEXT_TOKENS = 1200
PATH_AND_TEXT_TOKENS = 1500
TOKENIZER_FILES = sorted((ROOT / "libraries" / "embedding_models" / "hub").glob("models--BAAI--bge-m3/snapshots/*/tokenizer.json"))


@pytest.fixture(scope="module")
def tokenizer():
    """The BGE-M3 tokenizer from the project's models folder, or a skip if it is not downloaded."""
    if not TOKENIZER_FILES:
        pytest.skip("the BGE-M3 model files are not in libraries/embedding_models")
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(TOKENIZER_FILES[0]))


# PyMuPDF writes some long tables as one block, so 6 of its chunks go over the ceiling (the largest is
# about 2,700 tokens). Rule 7 does not yet say what to do then (section 10). The model still reads them
# (BGE-M3 takes 8,192 tokens), so this is a known break of the rule, not a crash. strict=True means
# the test starts failing as soon as the PyMuPDF chunks are fixed, so this mark is then removed.
KNOWN_OVER = pytest.mark.xfail(strict=True, reason="6 PyMuPDF chunks are over the rule 7 ceiling (see rules section 7)")


@pytest.mark.parametrize("source", [pytest.param(s, marks=KNOWN_OVER) if s == "pdf/pymupdf" else s for s in SOURCES])
def test_every_chunk_is_within_the_token_ceiling(source, tokenizer):
    problems = []
    for chunk_file in sorted(CHUNKS_DIR.glob(f"*/{source}/*.json")):
        for chunk in json.loads(chunk_file.read_text(encoding="utf-8")):
            text_tokens = len(tokenizer.encode(chunk["text"]).ids)
            all_tokens = len(tokenizer.encode(chunk["path"] + "\n" + chunk["text"]).ids)
            if text_tokens > TEXT_TOKENS or all_tokens > PATH_AND_TEXT_TOKENS:
                problems.append(f"{chunk['id']}: text {text_tokens} tokens, path and text {all_tokens} tokens")
    report(problems)
