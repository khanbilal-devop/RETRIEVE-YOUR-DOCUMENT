"""Tests for the parts of the enriched loading that do not need Qdrant or a model:
what is stored next to each chunk's vectors, the text that is embedded, and reading the chunks
of one source.

The reading test writes a few small files in a temporary folder and points read_chunks there,
so the tests never touch the real data.
"""

import json
import sys
from types import ModuleType

from src.embedding import embed_chunks
from src.indexing import load_qdrant
from src.indexing.load_qdrant import make_keyword_text, make_payload


# ---- helpers used by the tests ---------------------------------------------


def chunk(locations, parser=None, chunk_id="c1"):
    """A small enriched chunk with the given locations."""
    item = {
        "id": chunk_id, "text": "Some text.", "path": "Guide > Setup", "doc_key": ["guide"],
        "company": "Acme", "format": "md", "locations": locations,
        "enrichment": {"summary": "How to set it up.", "questions": ["How do I install it?", "What is needed?"],
                       "keywords": ["setup", "install"], "related_words": ["configure"]},
    }
    if parser:
        item["parser"] = parser
    return item


def write_chunks(folder, relative, chunks):
    file = folder / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(chunks), encoding="utf-8")


# ============================================================================
# GROUP 1: where a chunk sits, for every format
# ============================================================================


def test_a_markdown_chunk_keeps_its_first_and_last_line():
    payload = make_payload(chunk([{"line": 12, "heading": "Setup"}, {"line": 4, "heading": "Setup"}]))
    assert payload["first_line"] == 4 and payload["last_line"] == 12
    assert "parser" not in payload


def test_a_pdf_chunk_keeps_its_pages_and_its_parser():
    payload = make_payload(chunk([{"page": 2, "heading": "Setup"}, {"page": 3, "heading": "Use"}], parser="docling"))
    assert payload["first_page"] == 2 and payload["last_page"] == 3
    assert payload["parser"] == "docling"
    assert "first_line" not in payload


def test_a_docx_chunk_keeps_its_positions():
    payload = make_payload(chunk([{"position": 7, "heading": "Setup"}, {"position": 9, "heading": "Setup"}]))
    assert payload["first_position"] == 7 and payload["last_position"] == 9


# ============================================================================
# GROUP 2: the text that is embedded or counted
# ============================================================================


def test_the_keyword_text_is_the_keywords_then_the_related_words():
    assert make_keyword_text(chunk([{"line": 1}])) == "setup\ninstall\nconfigure"


def test_the_summary_questions_text_is_the_summary_then_one_question_per_line():
    text = embed_chunks.make_text(chunk([{"line": 1}]), "summary_questions")
    assert text == "How to set it up.\nHow do I install it?\nWhat is needed?"


def test_a_chunk_with_no_questions_gets_its_summary_only():
    item = chunk([{"line": 1}])
    item["enrichment"]["questions"] = []
    assert embed_chunks.make_text(item, "summary_questions") == "How to set it up."


# ============================================================================
# GROUP 3: reading the chunks of one source
# ============================================================================


def test_only_the_chosen_source_is_read_in_file_order(monkeypatch, tmp_path):
    # Point read_chunks at a temporary enriched_chunks folder.
    monkeypatch.setattr(embed_chunks, "path_setting", lambda config, key: tmp_path)
    write_chunks(tmp_path, "Acme/pdf/docling/b guide.json", [chunk([{"page": 1}], "docling", "b1")])
    write_chunks(tmp_path, "Acme/pdf/docling/a guide.json", [chunk([{"page": 1}], "docling", "a1"),
                                                             chunk([{"page": 2}], "docling", "a2")])
    write_chunks(tmp_path, "Acme/pdf/pymupdf/a guide.json", [chunk([{"page": 1}], "pymupdf", "p1")])
    write_chunks(tmp_path, "Acme/md/a guide.json", [chunk([{"line": 1}], chunk_id="m1")])

    assert [c["id"] for c in embed_chunks.read_chunks(None, "pdf/docling")] == ["a1", "a2", "b1"]
    assert [c["id"] for c in embed_chunks.read_chunks(None)] == ["m1"]                 # no source = Markdown
    assert [c["id"] for c in embed_chunks.read_chunks(2, "pdf/docling")] == ["a1", "a2"]   # limit = first 2


def test_the_bm25_model_comes_from_the_local_models_folder(monkeypatch):
    made = {}

    class StandInSparseTextEmbedding:
        def __init__(self, name, cache_dir):
            made.update(name=name, cache_dir=cache_dir)

    library = ModuleType("fastembed")
    library.SparseTextEmbedding = StandInSparseTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", library)
    model = load_qdrant.load_bm25_model()
    assert isinstance(model, StandInSparseTextEmbedding) and made["name"] == "Qdrant/bm25"
    assert made["cache_dir"].endswith("libraries/embedding_models/fastembed")
