"""Tests for the chunking runner (src/chunking/runner.py).

Each test writes a few small parsed documents in a temporary folder, runs the runner on them and
checks where the chunk files went. They never touch the real data.
"""

import json

from src.chunking import runner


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
    saved, _ = runner.run(parsed, chunks)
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
    saved, _ = runner.run(parsed, chunks, sources=["docx"])
    assert [path.relative_to(chunks).as_posix() for path, _ in saved] == ["Acme/docx/guide.json"]


# The chunk file holds a list of chunks, with the details of the parsed document.
def test_the_saved_file_is_a_list_of_chunks(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Acme", "md", "guide")
    saved, _ = runner.run(parsed, chunks)
    (path, count), = saved
    written = json.loads(path.read_text(encoding="utf-8"))
    assert count == len(written) == 1
    assert (written[0]["id"], written[0]["company"], written[0]["format"]) == ("d1_1", "Acme", "md")


# Saving writes to a temporary file first, so no .tmp file is left behind.
def test_no_temporary_file_is_left(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Acme", "md", "guide")
    runner.run(parsed, chunks)
    assert list(chunks.rglob("*.tmp")) == []


# Running twice gives the same files, so the runner is safe to repeat.
def test_running_twice_gives_identical_files(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Acme", "md", "guide")
    runner.run(parsed, chunks)
    first = (chunks / "Acme" / "md" / "guide.json").read_bytes()
    runner.run(parsed, chunks)
    assert (chunks / "Acme" / "md" / "guide.json").read_bytes() == first


# Every company is chunked, in name order.
def test_every_company_is_chunked(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Zeta", "md", "guide")
    write_parsed(parsed, "Acme", "md", "guide")
    saved, _ = runner.run(parsed, chunks)
    assert [path.relative_to(chunks).parts[0] for path, _ in saved] == ["Acme", "Zeta"]


# A file that is not a parsed document is not picked up: only .json files are read.
def test_only_json_files_are_read(tmp_path):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Acme", "md", "guide")
    (parsed / "Acme" / "md" / "notes.txt").write_text("not a parsed document")
    saved, _ = runner.run(parsed, chunks)
    assert len(saved) == 1


# A missing parsed folder stops the run with a clear error.
def test_a_missing_parsed_folder_raises(tmp_path):
    import pytest

    with pytest.raises(NotADirectoryError):
        runner.run(tmp_path / "nope", tmp_path / "chunks")


# The test list (SAMPLE_FILES) limits the run to the named documents.
def test_the_sample_list_limits_the_run(tmp_path, monkeypatch):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Acme", "md", "guide")
    write_parsed(parsed, "Acme", "md", "prices")
    monkeypatch.setattr(runner, "SAMPLE_FILES", {"Acme": ["prices"]})
    saved, _ = runner.run(parsed, chunks)
    assert [path.name for path, _ in saved] == ["prices.json"]


# main() reads the two folders from the config, runs, and prints the counts per source.
def test_main_reads_the_config_and_prints_counts(tmp_path, monkeypatch, capsys):
    parsed, chunks = tmp_path / "parsed", tmp_path / "chunks"
    write_parsed(parsed, "Acme", "md", "guide")
    write_parsed(parsed, "Acme", "pdf/docling", "guide", parser="docling")
    settings = {"paths": {"parsed_dir": str(parsed), "chunks_dir": str(chunks)}}
    monkeypatch.setattr(runner, "load_config", lambda: settings)

    code = runner.main()

    printed = capsys.readouterr().out
    assert code == 0
    assert "md: 1 documents, 1 chunks" in printed
    assert "pdf/docling: 1 documents, 1 chunks" in printed
    assert "docx: 0 documents, 0 chunks" in printed
    assert "chunked 2 documents, problems 0" in printed
