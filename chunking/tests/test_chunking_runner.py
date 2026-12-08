"""Tests for the chunking runner (chunking/src/runner.py).

Each test writes a few small parsed documents in a temporary folder, runs the runner on them and
checks where the chunk files went. They never touch the real data.
"""

import json

from chunking.src import runner


def write_parsed(parsed_dir, company, source, doc_key, parser=None):
    """Write one small parsed document to parsed/<company>/<source>/<doc_key>.json."""
    paragraph = {"type": "paragraph", "location": {"page": 1}, "text": "A sentence with more than ten words, so it is never small."}
    document = {"doc_id": "d1", "doc_key": [doc_key], "company": company, "format": source.split("/")[0],
                "content": {"title": None, "level": 0, "location": None, "blocks": [paragraph], "sections": []}}
    if parser:
        document["parser"] = parser
    file = parsed_dir / company / source / f"{doc_key}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(document), encoding="utf-8")


# Every source is chunked into the same folder under chunks/ as it had under parsed/.
def test_each_source_goes_to_its_own_folder(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Acme", "md", "guide")
    write_parsed(parsed, "Acme", "docx", "guide")
    write_parsed(parsed, "Acme", "pdf/pymupdf", "guide", parser="pymupdf")
    write_parsed(parsed, "Acme", "pdf/docling", "guide", parser="docling")
    saved = runner.run(parsed, chunks)
    places = sorted(path.relative_to(chunks).as_posix() for path, _ in saved)
    assert places == ["Acme/docx/guide.json", "Acme/md/guide.json", "Acme/pdf/docling/guide.json", "Acme/pdf/pymupdf/guide.json"]


# The two PDF parsers give chunks with different ids for the same file.
def test_the_two_pdf_parsers_give_different_chunk_ids(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Acme", "pdf/pymupdf", "guide", parser="pymupdf")
    write_parsed(parsed, "Acme", "pdf/docling", "guide", parser="docling")
    runner.run(parsed, chunks)
    ids = [json.loads((chunks / "Acme" / "pdf" / p / "guide.json").read_text())[0]["id"] for p in ("pymupdf", "docling")]
    assert ids == ["d1_pymupdf_1", "d1_docling_1"]


# A source can be chosen, and a company without that source is skipped.
def test_only_the_chosen_sources_are_chunked(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Acme", "md", "guide")
    write_parsed(parsed, "Acme", "docx", "guide")
    saved = runner.run(parsed, chunks, sources=["docx"])
    assert [path.relative_to(chunks).as_posix() for path, _ in saved] == ["Acme/docx/guide.json"]
