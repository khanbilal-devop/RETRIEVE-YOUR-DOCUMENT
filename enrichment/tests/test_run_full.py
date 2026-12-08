"""Tests for the parts of enrichment/src/run_full.py that do not need the model:
finding the chunk files of every source, and the whole-document text each one gets.

Each test writes a few small files in a temporary folder and points the script's folders there,
so the tests never touch the real data and never load vLLM.
"""

import json

from enrichment.src import run_full


# ---- helpers used by the tests ---------------------------------------------


def clean(name):
    """A stand-in for the tested script's clean(): lower case is enough here."""
    return name.lower()


def chunk(text, path="Guide > Setup"):
    return {"id": "x", "text": text, "path": path}


def write_chunks(chunks_dir, relative, chunks):
    file = chunks_dir / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(chunks), encoding="utf-8")


def set_folders(monkeypatch, tmp_path):
    """Point the script at folders inside tmp_path. Returns (chunks, documents, results)."""
    folders = tmp_path / "chunks", tmp_path / "document", tmp_path / "results"
    monkeypatch.setattr(run_full, "CHUNKS_DIR", folders[0])
    monkeypatch.setattr(run_full, "DOCS_DIR", folders[1])
    monkeypatch.setattr(run_full, "OUT_DIR", folders[2])
    return folders


# ============================================================================
# GROUP 1: the whole-document text
# ============================================================================


def test_the_document_of_a_non_markdown_source_is_its_chunks_in_order():
    chunks = [chunk("First part.", "Guide > Setup"), chunk("Second part.", "Guide > Setup"), chunk("Third.", "Guide > Use")]
    text = run_full.document_from_chunks(chunks)
    assert text == "## Guide > Setup\nFirst part.\nSecond part.\n\n## Guide > Use\nThird."


def test_a_markdown_chunk_file_gets_the_original_markdown_file(monkeypatch, tmp_path):
    _, documents, _ = set_folders(monkeypatch, tmp_path)
    (documents / "Acme" / "md").mkdir(parents=True)
    (documents / "Acme" / "md" / "Guide.md").write_text("# Guide\nThe original.", encoding="utf-8")
    markdown_files = run_full.markdown_documents(clean)
    relative = run_full.Path("Acme/md/guide.json")
    assert run_full.document_text(relative, [chunk("ignored")], markdown_files, clean) == "# Guide\nThe original."


def test_a_pdf_chunk_file_gets_its_own_chunks_not_the_markdown(monkeypatch, tmp_path):
    _, documents, _ = set_folders(monkeypatch, tmp_path)
    (documents / "Acme" / "md").mkdir(parents=True)
    (documents / "Acme" / "md" / "Guide.md").write_text("# Guide\nThe original.", encoding="utf-8")
    markdown_files = run_full.markdown_documents(clean)
    relative = run_full.Path("Acme/pdf/docling/guide.json")
    text = run_full.document_text(relative, [chunk("As Docling read it.")], markdown_files, clean)
    assert "As Docling read it." in text and "The original." not in text


def test_a_markdown_chunk_file_without_its_document_gets_none(monkeypatch, tmp_path):
    set_folders(monkeypatch, tmp_path)
    relative = run_full.Path("Acme/md/guide.json")
    assert run_full.document_text(relative, [chunk("x")], {}, clean) is None


# ============================================================================
# GROUP 2: finding the files to do
# ============================================================================


def test_every_source_is_found_and_done_files_are_skipped(monkeypatch, tmp_path):
    chunks_dir, documents, results = set_folders(monkeypatch, tmp_path)
    (documents / "Acme" / "md").mkdir(parents=True)
    (documents / "Acme" / "md" / "Guide.md").write_text("# Guide", encoding="utf-8")
    for source in ("md", "docx", "pdf/pymupdf", "pdf/docling"):
        write_chunks(chunks_dir, f"Acme/{source}/guide.json", [chunk("Some text.")])
    # The md file is done already: it has a result file.
    write_chunks(results, "Acme/md/guide.json", [chunk("Some text.")])

    all_files, pending, no_document = run_full.find_pending(clean)
    assert len(all_files) == 4
    assert sorted(f.relative_to(chunks_dir).as_posix() for f, _ in pending) == [
        "Acme/docx/guide.json", "Acme/pdf/docling/guide.json", "Acme/pdf/pymupdf/guide.json"]
    assert no_document == []


def test_only_the_chosen_sources_are_found(monkeypatch, tmp_path):
    chunks_dir, _, _ = set_folders(monkeypatch, tmp_path)
    monkeypatch.setattr(run_full, "SOURCES", ["docx"])
    write_chunks(chunks_dir, "Acme/docx/guide.json", [chunk("Some text.")])
    write_chunks(chunks_dir, "Acme/pdf/docling/guide.json", [chunk("Some text.")])
    assert [f.relative_to(chunks_dir).as_posix() for f in run_full.find_chunk_files(chunks_dir)] == ["Acme/docx/guide.json"]


def test_a_markdown_chunk_file_with_no_document_is_reported(monkeypatch, tmp_path):
    chunks_dir, _, _ = set_folders(monkeypatch, tmp_path)
    write_chunks(chunks_dir, "Acme/md/lost.json", [chunk("Some text.")])
    _, pending, no_document = run_full.find_pending(clean)
    assert pending == [] and [f.name for f in no_document] == ["lost.json"]
