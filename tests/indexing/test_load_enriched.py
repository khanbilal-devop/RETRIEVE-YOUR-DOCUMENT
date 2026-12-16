"""Tests for load_enriched() in src/indexing/load_qdrant.py: filling one Qdrant collection.

No server and no model are needed: QdrantClient is swapped for Qdrant's in-memory mode, and the
BM25 model for a small stand-in that counts words. The chunks and vectors are small ones written
to a temporary folder, so these tests never touch the real data.
"""

import json
import uuid
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector

from src.indexing import load_qdrant


# ---- helpers used by the tests ---------------------------------------------


def chunk(chunk_id, keywords, related_words=()):
    """A small enriched chunk with the given keywords."""
    return {
        "id": chunk_id, "text": "Text of " + chunk_id, "path": "Guide > Setup", "doc_key": ["guide"],
        "company": "Acme", "format": "md", "locations": [{"line": 1, "heading": "Setup"}],
        "enrichment": {"summary": "s", "questions": ["q?"], "keywords": list(keywords),
                       "related_words": list(related_words)},
    }


def word_counts(text):
    """Stand-in for a BM25 vector: one index per word (a fixed number), each with value 1."""
    words = sorted(set(text.lower().split()))
    indices = np.array([zlib.crc32(word.encode()) % 100000 for word in words], dtype=np.int64)
    return SimpleNamespace(indices=indices, values=np.ones(len(words), dtype=np.float32))


class FakeBM25:
    """Has the two methods load_enriched uses from fastembed's SparseTextEmbedding."""

    def embed(self, texts):
        return [word_counts(text) for text in texts]

    def query_embed(self, text):
        return [word_counts(text)]


def write_vectors(folder, ids, size=4, shift=0.0):
    """Save one vector per id (each different, scaled to length 1), like layer 5 does."""
    folder.mkdir(parents=True, exist_ok=True)
    vectors = np.eye(max(len(ids), size), size, dtype=np.float32)[:len(ids)] + 0.01 + shift
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(folder / "vectors.npy", vectors)
    (folder / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    return vectors


@pytest.fixture
def server(monkeypatch):
    """An in-memory Qdrant used where load_enriched asks for the server, and the stand-in BM25."""
    memory = QdrantClient(":memory:")
    monkeypatch.setattr(load_qdrant, "QdrantClient", lambda url: memory)
    monkeypatch.setattr(load_qdrant, "load_bm25_model", lambda: FakeBM25())
    return memory


@pytest.fixture
def chunks(monkeypatch):
    """Three chunks, returned by read_chunks instead of the real files. Records which source was asked for."""
    items = [chunk("c1", ["install", "setup"]), chunk("c2", ["billing"], ["invoice"]), chunk("c3", [])]
    asked = []

    def read_chunks(limit, source=None):
        asked.append(source)
        return items

    monkeypatch.setattr(load_qdrant, "read_chunks", read_chunks)
    return asked


@pytest.fixture
def folders(tmp_path):
    """The two vector folders: text and summary_questions, for the same three chunks."""
    text, summary = tmp_path / "plain_chunk", tmp_path / "summary_questions"
    write_vectors(text, ["c1", "c2", "c3"])
    write_vectors(summary, ["c1", "c2", "c3"], shift=0.2)
    return text, summary


# ============================================================================
# GROUP 1: the record id
# ============================================================================


def test_a_chunk_id_always_gives_the_same_valid_uuid():
    first = load_qdrant.make_uuid("Acme/md/guide.md#3")
    assert first == load_qdrant.make_uuid("Acme/md/guide.md#3")
    assert first != load_qdrant.make_uuid("Acme/md/guide.md#4")
    assert str(uuid.UUID(first)) == first


# ============================================================================
# GROUP 2: loading a collection
# ============================================================================


def test_every_chunk_gets_one_record_with_three_vectors_and_its_payload(server, chunks, folders, capsys):
    load_qdrant.load_enriched(*folders, collection="enriched_test", source="docx")

    assert server.count("enriched_test").count == 3
    point, = server.retrieve("enriched_test", [load_qdrant.make_uuid("c2")], with_vectors=True, with_payload=True)
    assert set(point.vector) == {"text", "summary_questions", "keywords"}
    assert len(point.vector["text"]) == 4 and len(point.vector["summary_questions"]) == 4
    assert point.payload["chunk_id"] == "c2" and point.payload["text"] == "Text of c2"
    assert chunks == ["docx"]                                       # the chunks of the asked source were read
    assert "self-check (text vector): ok" in capsys.readouterr().out


def test_the_collection_has_two_cosine_vectors_and_a_bm25_keyword_index(server, chunks, folders):
    load_qdrant.load_enriched(*folders, collection="enriched_test")
    params = server.get_collection("enriched_test").config.params
    assert {name: v.distance.value for name, v in params.vectors.items()} == {"text": "Cosine", "summary_questions": "Cosine"}
    assert params.sparse_vectors["keywords"].modifier.value == "idf"


def test_the_keyword_index_finds_a_chunk_by_a_related_word(server, chunks, folders):
    load_qdrant.load_enriched(*folders, collection="enriched_test")
    question = word_counts("invoice")
    answer = server.query_points("enriched_test", query=SparseVector(indices=question.indices.tolist(),
                                 values=question.values.tolist()), using="keywords", limit=1, with_payload=True)
    assert answer.points[0].payload["chunk_id"] == "c2"


def test_a_chunk_with_no_keywords_is_still_loaded_and_counted(server, chunks, folders, capsys):
    load_qdrant.load_enriched(*folders, collection="enriched_test")
    assert "chunks with no keywords and no related words: 1" in capsys.readouterr().out
    assert len(server.retrieve("enriched_test", [load_qdrant.make_uuid("c3")])) == 1


def test_records_are_sent_in_batches_and_none_is_lost(server, chunks, folders, monkeypatch, capsys):
    monkeypatch.setattr(load_qdrant, "BATCH_SIZE", 2)
    load_qdrant.load_enriched(*folders, collection="enriched_test")
    out = capsys.readouterr().out
    assert "added 2 of 3" in out and "added 3 of 3" in out
    assert server.count("enriched_test").count == 3


def test_a_second_run_replaces_the_collection_instead_of_doubling_it(server, chunks, folders, capsys):
    load_qdrant.load_enriched(*folders, collection="enriched_test")
    load_qdrant.load_enriched(*folders, collection="enriched_test")
    assert server.count("enriched_test").count == 3
    assert "deleted the old collection: enriched_test" in capsys.readouterr().out


# ============================================================================
# GROUP 3: bad input stops the load with a clear message
# ============================================================================


def test_vector_sets_in_a_different_order_stop_before_the_server_is_used(server, chunks, folders):
    text, summary = folders
    write_vectors(summary, ["c2", "c1", "c3"])
    with pytest.raises(SystemExit, match="not in the same order"):
        load_qdrant.load_enriched(text, summary, collection="enriched_test")
    assert not server.collection_exists("enriched_test")


@pytest.mark.parametrize("short", ["plain_chunk", "summary_questions"])
def test_fewer_vectors_than_ids_stop_the_load(server, chunks, folders, short):
    folder = dict(zip(["plain_chunk", "summary_questions"], folders))[short]
    np.save(folder / "vectors.npy", np.load(folder / "vectors.npy")[:2])
    with pytest.raises(SystemExit, match="ids.json and vectors.npy do not have the same length"):
        load_qdrant.load_enriched(*folders, collection="enriched_test")
    assert not server.collection_exists("enriched_test")


def test_an_id_with_no_chunk_stops_the_load(server, chunks, tmp_path):
    text, summary = tmp_path / "plain_chunk", tmp_path / "summary_questions"
    write_vectors(text, ["c1", "gone"])
    write_vectors(summary, ["c1", "gone"])
    with pytest.raises(SystemExit, match="1 ids have no chunk"):
        load_qdrant.load_enriched(text, summary, collection="enriched_test")
    assert not server.collection_exists("enriched_test")


def test_a_missing_vector_file_raises(server, chunks, folders):
    (folders[1] / "vectors.npy").unlink()
    with pytest.raises(FileNotFoundError):
        load_qdrant.load_enriched(*folders, collection="enriched_test")


def test_a_count_that_does_not_match_stops_the_load(server, chunks, folders, monkeypatch):
    # A server that keeps fewer records than it was sent.
    monkeypatch.setattr(server, "count", lambda collection_name: SimpleNamespace(count=1))
    with pytest.raises(SystemExit, match="The count does not match"):
        load_qdrant.load_enriched(*folders, collection="enriched_test")


def test_the_keyword_check_shows_what_the_keyword_index_finds(server, monkeypatch, folders, capsys):
    items = [chunk("c1", ["chatbot"]), chunk("c2", ["billing"]), chunk("c3", [])]
    monkeypatch.setattr(load_qdrant, "read_chunks", lambda limit, source=None: items)
    load_qdrant.load_enriched(*folders, collection="enriched_test", source="md")
    found = capsys.readouterr().out.split("keyword check, 'AI chatbot Zia':")[1].strip().splitlines()
    # One line only: c1, the one chunk with the word, with its score and path.
    assert len(found) == 1 and found[0].endswith(" Guide > Setup") and float(found[0].split()[0]) > 0
