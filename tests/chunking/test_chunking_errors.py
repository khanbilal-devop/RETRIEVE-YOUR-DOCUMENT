"""Negative tests for the chunking layer: what happens when the input is wrong.

The chunk builder checks every parsed document before chunking it, and raises a ValueError whose
message says what is wrong and where. The runner turns such an error (or broken JSON) into a
reported problem, skips that file and goes on; main() then exits with code 1. These tests check
both the behaviour and that each error message is clear enough to act on.
"""

import json

import pytest

from src.chunking import runner
from src.chunking.chunk_builder import build_chunks, check_document


# ---- helpers used by the tests ---------------------------------------------


def good_document():
    """A small valid parsed document: one titled section with one paragraph."""
    paragraph = {"type": "paragraph", "location": {"line": 3}, "text": "A sentence with more than ten words, so it is never small."}
    section = {"title": "Prices", "level": 1, "location": None, "blocks": [paragraph], "sections": []}
    return {
        "doc_id": "d1",
        "doc_key": ["guide"],
        "company": "Acme",
        "format": "md",
        "content": {"title": None, "level": 0, "location": None, "blocks": [], "sections": [section]},
    }


def first_block(doc):
    """The paragraph block of good_document(), to break it in a test."""
    return doc["content"]["sections"][0]["blocks"][0]


def error_of(doc):
    """The message of the ValueError that build_chunks raises for this document."""
    with pytest.raises(ValueError) as caught:
        build_chunks(doc)
    return str(caught.value)


# ============================================================================
# GROUP 1: the builder refuses a document that is not a parsed document
# ============================================================================


# The valid document passes the check, so the tests below fail only for the thing they break.
def test_a_valid_document_passes_the_check():
    check_document(good_document())
    assert len(build_chunks(good_document())) == 1


# A document that is not a JSON object (for example a list) is refused, and the message says what it got.
def test_a_document_that_is_not_an_object_is_refused():
    with pytest.raises(ValueError, match="must be a JSON object, not list"):
        build_chunks([])


# Each missing top-level field is named in the message.
@pytest.mark.parametrize("field", ["doc_id", "doc_key", "company", "format", "content"])
def test_a_missing_document_field_is_named(field):
    doc = good_document()
    del doc[field]
    assert f"no '{field}' field" in error_of(doc)


# A section without its blocks or sub-sections is refused, and the message names the field.
@pytest.mark.parametrize("field", ["title", "blocks", "sections"])
def test_a_section_missing_a_field_is_named(field):
    doc = good_document()
    del doc["content"]["sections"][0][field]
    assert f"a section has no '{field}' field" in error_of(doc)


# An unknown block type is refused, and the message lists the types we know.
def test_an_unknown_block_type_is_refused():
    doc = good_document()
    first_block(doc)["type"] = "picture"
    message = error_of(doc)
    assert "unknown block type 'picture'" in message
    assert "paragraph" in message and "table" in message


# A block with no type at all is refused too.
def test_a_block_without_a_type_is_refused():
    doc = good_document()
    del first_block(doc)["type"]
    assert "unknown block type None" in error_of(doc)


# A paragraph without its text is refused.
def test_a_paragraph_without_text_is_refused():
    doc = good_document()
    del first_block(doc)["text"]
    assert "the paragraph block has no 'text' field" in error_of(doc)


# A block without a location is refused, because every chunk must say where it came from.
def test_a_block_without_a_location_is_refused():
    doc = good_document()
    del first_block(doc)["location"]
    assert "has no 'location' field" in error_of(doc)


# A list without its items, or an item without its depth, is refused.
def test_a_broken_list_is_refused():
    doc = good_document()
    doc["content"]["sections"][0]["blocks"][0] = {"type": "list", "location": {"line": 3}, "ordered": False, "items": [{"text": "a"}]}
    assert "a list item needs 'text' and 'depth'" in error_of(doc)
    del doc["content"]["sections"][0]["blocks"][0]["items"]
    assert "the list block has no 'items' field" in error_of(doc)


# A table row with more cells than the header would lose a cell when written out, so it is refused.
def test_a_table_row_that_does_not_fit_its_header_is_refused():
    doc = good_document()
    doc["content"]["sections"][0]["blocks"][0] = {
        "type": "table", "location": {"line": 3}, "header": ["Model", "Price"], "rows": [["A1", "10", "extra"]],
    }
    assert "a table row has 3 cells but the header has 2" in error_of(doc)


# The message says where the problem is: the company, the document, the section and the block number.
def test_the_message_names_the_place_of_the_problem():
    doc = good_document()
    first_block(doc)["type"] = "picture"
    assert error_of(doc).startswith("Acme/guide > Prices, block 1:")


# ============================================================================
# GROUP 2: the runner reports a bad file, skips it and goes on
# ============================================================================


def write_file(parsed_dir, name, text):
    """Write a file with this exact text to parsed/Acme/md/<name>.json."""
    file = parsed_dir / "Acme" / "md" / f"{name}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")
    return file


# Broken JSON is reported as "not valid JSON", the good file is still chunked.
def test_broken_json_is_reported_and_the_run_goes_on(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_file(parsed, "broken", "{ this is not json")
    write_file(parsed, "guide", json.dumps(good_document()))
    saved, problems = runner.run(parsed, chunks)
    assert [path.name for path, _ in saved] == ["guide.json"]
    assert len(problems) == 1
    assert "broken.json: not valid JSON" in problems[0]
    assert not (chunks / "Acme" / "md" / "broken.json").exists()  # nothing is written for a bad file


# A parsed file that is valid JSON but not a parsed document is reported with the builder's message.
def test_a_document_with_a_missing_field_is_reported(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    doc = good_document()
    del doc["content"]
    write_file(parsed, "guide", json.dumps(doc))
    saved, problems = runner.run(parsed, chunks)
    assert saved == []
    assert problems == [f"{parsed / 'Acme' / 'md' / 'guide.json'}: the parsed document has no 'content' field"]


# A missing parsed folder: main() prints a clear error and exits with code 1, without a traceback.
def test_main_reports_a_missing_parsed_folder_with_exit_code_1(tmp_path, monkeypatch, capsys):
    settings = {"paths": {"parsed_dir": str(tmp_path / "nope"), "chunks_dir": str(tmp_path / "chunks")}}
    monkeypatch.setattr(runner, "load_config", lambda: settings)
    assert runner.main() == 1
    assert "error: parsed folder not found" in capsys.readouterr().err


# A bad file: main() still chunks the rest, prints the problem, and exits with code 1.
def test_main_exits_with_1_when_a_file_fails(tmp_path, monkeypatch, capsys):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_file(parsed, "broken", "not json")
    write_file(parsed, "guide", json.dumps(good_document()))
    settings = {"paths": {"parsed_dir": str(parsed), "chunks_dir": str(chunks)}}
    monkeypatch.setattr(runner, "load_config", lambda: settings)
    assert runner.main() == 1
    printed = capsys.readouterr().out
    assert "chunked 1 documents, problems 1" in printed
    assert "problem:" in printed and "broken.json" in printed
