"""Tests for the parts of the enriched retrieval that do not need Qdrant or a model:
merging the three result lists, what is saved for each chunk, and the file names of a run.
"""

from types import SimpleNamespace

from retrieval.src.retrieve_enriched_reranked_top5 import file_names
from retrieval.src.retrieve_enriched_top5 import merge_with_rrf
from retrieval.src.retrieve_enriched_top50 import make_found


# ---- helpers used by the tests ---------------------------------------------


def point(chunk_id):
    """A stand-in for a Qdrant point: only its payload is read."""
    return SimpleNamespace(payload={"chunk_id": chunk_id})


def payload(**where):
    """A stored chunk, with the given location fields (first_line=..., first_page=..., ...)."""
    stored = {"chunk_id": "c1", "text": "Some text.", "company": "Acme", "path": "Guide > Setup",
              "doc_key": ["guide", "guide copy"], "format": "pdf", "locations": [], "parser": "docling"}
    stored.update(where)
    return stored


# ============================================================================
# GROUP 1: merging the three lists
# ============================================================================


def test_a_chunk_found_by_two_searches_comes_before_one_found_by_one():
    lists = {"text": [point("a"), point("b")], "keywords": [point("b"), point("c")]}
    merged = merge_with_rrf(lists)
    assert [chunk_id for chunk_id, _, _, _ in merged] == ["b", "a", "c"]
    assert merged[0][3] == {"text": 2, "keywords": 1}        # where each search had put "b"


# ============================================================================
# GROUP 2: what is saved for each chunk
# ============================================================================


def test_a_pdf_chunk_is_saved_with_its_pages():
    found = make_found(1, "c1", 0.0323, payload(first_page=2, last_page=3), {"text": 1})
    assert found["first_page"] == 2 and found["last_page"] == 3
    assert found["doc_key"] == "guide | guide copy"
    assert list(found)[-1] == "text"          # the text comes last, as in the other files


def test_a_markdown_chunk_is_saved_with_its_lines_as_before():
    found = make_found(1, "c1", 0.0323, payload(first_line=4, last_line=9), {"text": 1})
    assert list(found) == ["rank", "chunk_id", "rrf_points", "found_in", "company", "doc_key", "path",
                           "first_line", "last_line", "text"]


# ============================================================================
# GROUP 3: the files of a run
# ============================================================================


def test_the_markdown_run_keeps_its_old_file_names():
    in_file, name, out_file, _ = file_names("enriched_chunks")
    assert in_file.name == "enriched_chunks_filtered_top50.json"
    assert name == "enriched_chunks_filtered_reranked"
    assert out_file.name == "enriched_chunks_filtered_reranked_top5.json"


def test_another_collection_gets_its_own_files():
    in_file, _, out_file, partial_file = file_names("enriched_chunks_docx")
    assert in_file.name == "enriched_chunks_docx_filtered_top50.json"
    assert out_file.name == "enriched_chunks_docx_filtered_reranked_top5.json"
    assert partial_file.name == "enriched_chunks_docx_filtered_reranked_top5.partial.json"
