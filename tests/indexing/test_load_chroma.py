"""Tests for src/indexing/load_chroma.py.

No server is needed: chromadb.HttpClient is swapped for Chroma's in-memory client, and the chunks
and vectors are small ones written to a temporary folder. So these tests never touch the real data.
"""

import json

import chromadb
import numpy as np
import pytest

from src.indexing import load_chroma


# ---- helpers used by the tests ---------------------------------------------


def chunk(chunk_id, locations=None, parser=None):
    """A small chunk with the fields load_chroma reads."""
    item = {
        "id": chunk_id, "text": "Text of " + chunk_id, "path": "Guide > Setup", "doc_key": ["guide", "setup"],
        "company": "Acme", "format": "md", "locations": locations or [{"line": 3, "heading": "Setup"}],
    }
    if parser:
        item["parser"] = parser
    return item


def write_vectors(folder, ids, size=4):
    """Save one vector per id (each different, scaled to length 1), like layer 5 does."""
    vectors = np.eye(max(len(ids), size), size, dtype=np.float32)[:len(ids)] + 0.01
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(folder / "vectors.npy", vectors)
    (folder / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    return vectors


@pytest.fixture
def client(monkeypatch):
    """An in-memory Chroma, used where load_chroma asks for the server. Starts empty for each test."""
    memory = chromadb.EphemeralClient()
    for old in memory.list_collections():
        memory.delete_collection(old.name)
    monkeypatch.setattr(load_chroma.chromadb, "HttpClient", lambda host, port: memory)
    return memory


@pytest.fixture
def chunks(monkeypatch):
    """Four chunks, returned by read_chunks instead of the real files. Records which source was asked for."""
    items = [chunk("c1"), chunk("c2"), chunk("c3"), chunk("c4")]
    asked = []

    def read_chunks(limit, source=None):
        asked.append(source)
        return items

    monkeypatch.setattr(load_chroma, "read_chunks", read_chunks)
    return asked


# ============================================================================
# GROUP 1: the metadata of a record
# ============================================================================


def test_a_markdown_chunk_keeps_its_lines_and_joins_the_doc_key():
    metadata = load_chroma.make_metadata(chunk("c1", [{"line": 9, "heading": "A"}, {"line": 2, "heading": "A"}]))
    assert metadata["first_line"] == 2 and metadata["last_line"] == 9
    assert metadata["doc_key"] == "guide | setup"
    assert "parser" not in metadata


def test_the_locations_are_saved_as_json_text():
    locations = [{"line": 2, "heading": "Café"}]
    metadata = load_chroma.make_metadata(chunk("c1", locations))
    assert json.loads(metadata["locations"]) == locations
    assert "Café" in metadata["locations"]                        # kept readable, not \u escapes


def test_a_pdf_chunk_keeps_its_pages_and_parser_and_a_docx_chunk_its_positions():
    pdf = load_chroma.make_metadata(chunk("c1", [{"page": 4}, {"page": 5}], parser="pymupdf"))
    assert pdf["first_page"] == 4 and pdf["last_page"] == 5 and pdf["parser"] == "pymupdf"
    docx = load_chroma.make_metadata(chunk("c1", [{"position": 7}]))
    assert docx["first_position"] == 7 and docx["last_position"] == 7


def test_every_metadata_value_is_a_plain_value_chroma_accepts():
    metadata = load_chroma.make_metadata(chunk("c1", [{"page": 1}], parser="docling"))
    assert all(isinstance(value, (str, int, float, bool)) for value in metadata.values())


# ============================================================================
# GROUP 2: loading a collection
# ============================================================================


def test_the_collection_holds_every_vector_with_its_text_and_metadata(client, chunks, tmp_path, capsys):
    write_vectors(tmp_path, ["c1", "c2", "c3", "c4"])
    load_chroma.load_variant(tmp_path, "plain_chunks_test", source="docx")

    collection = client.get_collection("plain_chunks_test")
    assert collection.count() == 4
    record = collection.get(ids=["c3"], include=["documents", "metadatas"])
    assert record["documents"] == ["Text of c3"]
    assert record["metadatas"][0]["company"] == "Acme"
    assert chunks == ["docx"]                                     # the chunks of the asked source were read
    assert "self-check: ok" in capsys.readouterr().out


def test_the_collection_measures_closeness_with_cosine(client, chunks, tmp_path):
    write_vectors(tmp_path, ["c1", "c2"])
    load_chroma.load_variant(tmp_path, "plain_chunks_test")
    assert client.get_collection("plain_chunks_test").configuration["hnsw"]["space"] == "cosine"


def test_records_are_sent_in_batches_and_none_is_lost(client, chunks, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(load_chroma, "BATCH_SIZE", 3)
    write_vectors(tmp_path, ["c1", "c2", "c3", "c4"])
    load_chroma.load_variant(tmp_path, "plain_chunks_test")
    out = capsys.readouterr().out
    assert "added 3 of 4" in out and "added 4 of 4" in out
    assert client.get_collection("plain_chunks_test").count() == 4


def test_a_second_run_replaces_the_collection_instead_of_doubling_it(client, chunks, tmp_path, capsys):
    write_vectors(tmp_path, ["c1", "c2", "c3"])
    load_chroma.load_variant(tmp_path, "plain_chunks_test")
    load_chroma.load_variant(tmp_path, "plain_chunks_test")
    assert client.get_collection("plain_chunks_test").count() == 3
    assert "deleted the old collection: plain_chunks_test" in capsys.readouterr().out


def test_other_collections_are_left_alone(client, chunks, tmp_path):
    write_vectors(tmp_path, ["c1", "c2"])
    load_chroma.load_variant(tmp_path, "plain_chunks_test")
    load_chroma.load_variant(tmp_path, "chunks_with_path_test")
    assert client.get_collection("plain_chunks_test").count() == 2


# ============================================================================
# GROUP 3: bad input stops the load with a clear message
# ============================================================================


def test_ids_and_vectors_of_different_lengths_stop_before_the_server_is_used(client, chunks, tmp_path):
    write_vectors(tmp_path, ["c1", "c2", "c3"])
    (tmp_path / "ids.json").write_text(json.dumps(["c1", "c2"]), encoding="utf-8")
    with pytest.raises(SystemExit, match="ids.json and vectors.npy do not have the same length"):
        load_chroma.load_variant(tmp_path, "plain_chunks_test")
    assert client.list_collections() == []


def test_an_id_with_no_chunk_stops_the_load(client, chunks, tmp_path):
    write_vectors(tmp_path, ["c1", "c2", "gone"])
    with pytest.raises(SystemExit, match="1 ids have no chunk"):
        load_chroma.load_variant(tmp_path, "plain_chunks_test")
    assert client.list_collections() == []


def test_a_missing_vector_file_raises(client, chunks, tmp_path):
    (tmp_path / "ids.json").write_text(json.dumps(["c1"]), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_chroma.load_variant(tmp_path, "plain_chunks_test")


def test_a_count_that_does_not_match_stops_the_load(chunks, tmp_path, monkeypatch):
    # A server that keeps fewer records than it was sent.
    class ShortCollection:
        def add(self, **records):
            pass

        def count(self):
            return 1

    class ShortServer:
        def list_collections(self):
            return []

        def create_collection(self, **settings):
            return ShortCollection()

    monkeypatch.setattr(load_chroma.chromadb, "HttpClient", lambda host, port: ShortServer())
    write_vectors(tmp_path, ["c1", "c2"])
    with pytest.raises(SystemExit, match="The count does not match"):
        load_chroma.load_variant(tmp_path, "plain_chunks_test")


def test_a_server_that_is_not_running_raises_an_error_the_runner_can_report(chunks, tmp_path, monkeypatch):
    def no_server(host, port):
        raise ValueError(f"Could not connect to a Chroma server at {host}:{port}")

    monkeypatch.setattr(load_chroma.chromadb, "HttpClient", no_server)
    write_vectors(tmp_path, ["c1"])
    with pytest.raises(ValueError, match="localhost:8000"):
        load_chroma.load_variant(tmp_path, "plain_chunks_test")
