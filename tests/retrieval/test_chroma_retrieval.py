"""Tests for the plain and with-path retrieval entry points: each accepts only its own chunk
type's collections and hands the chosen one to the shared Chroma search. No server or model is used."""

import pytest

from src.retrieval import common
from src.retrieval.plain import retrieve_top5 as plain
from src.retrieval.with_path import retrieve_top5 as with_path


@pytest.fixture
def searched(monkeypatch):
    """Swap the Chroma search for a stand-in that records which collection it was given."""
    names = []
    monkeypatch.setattr(plain, "retrieve_chroma_top5", names.append)
    monkeypatch.setattr(with_path, "retrieve_chroma_top5", names.append)
    return names


def test_with_no_name_each_type_searches_its_markdown_collection(searched):
    plain.main(["retrieve_top5"])
    with_path.main(["retrieve_top5"])
    assert searched == ["plain_chunks", "chunks_with_path"]


@pytest.mark.parametrize("name", ["plain_chunks_docx", "plain_chunks_pymupdf", "plain_chunks_docling"])
def test_plain_accepts_each_of_its_other_sources(searched, name):
    plain.main(["retrieve_top5", name])
    assert searched == [name]


@pytest.mark.parametrize("module, name", [
    (plain, "chunks_with_path_docx"),          # another chunk type
    (with_path, "plain_chunks"),
    (with_path, "enriched_chunks"),
    (plain, "plain_chunks_html"),              # a source we do not have
])
def test_a_collection_of_another_type_or_source_stops_before_any_search(searched, module, name):
    with pytest.raises(SystemExit, match=f"{name} is not a"):
        module.main(["retrieve_top5", name])
    assert searched == []


def test_the_error_lists_the_allowed_collections():
    with pytest.raises(SystemExit) as stop:
        common.pick_collection(["retrieve_top5", "x"], "chunks_with_path")
    assert "chunks_with_path, chunks_with_path_docx, chunks_with_path_pymupdf, chunks_with_path_docling" in str(stop.value)


@pytest.mark.parametrize("collection, folder, name", [
    ("plain_chunks", "md", "plain_chunks_top5.json"),
    ("chunks_with_path_docx", "docx", "chunks_with_path_top5.json"),
    ("plain_chunks_pymupdf", "pymupdf", "plain_chunks_top5.json"),
    ("enriched_chunks_docling", "docling", "enriched_chunks_top50.json"),
])
def test_each_run_is_saved_in_its_source_folder(collection, folder, name):
    ending = name.split("_")[-1].removesuffix(".json")       # top5 or top50
    path = common.retrieval_file(collection, ending)
    assert path.parts[-4:] == ("output", "retrieval", folder, name)
