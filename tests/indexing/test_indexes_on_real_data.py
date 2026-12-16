"""Check the built vector stores in output/indexes against the committed vectors.

The stores are git-ignored, so these tests skip when they are not there:
- Chroma: a copy of output/indexes/chroma_db is opened, so the real store is never changed.
- Qdrant: read only, from the running server at localhost:6333 (docker start qdrant); skipped if it is not running.
"""

import json
import shutil
import urllib.request

import pytest

from src.config.config import load_config, path_setting
from src.config.constants import VECTORS_DIR
from src.embedding.embed_chunks import SOURCES, short_name
from src.indexing.runner import CHROMA_COLLECTIONS, QDRANT_COLLECTION, collection_name

CONFIG = load_config()
VECTORS = path_setting(CONFIG, VECTORS_DIR)
CHROMA_DB = VECTORS.parent / "indexes" / "chroma_db"
QDRANT_URL = "http://localhost:6333"
CHROMA_FOLDERS = {"plain": "plain_chunk", "with_path": "plain_chunk_with_path"}


def saved_ids(folder, source):
    """The chunk ids layer 5 saved for one vector folder and source."""
    return json.loads((VECTORS / folder / short_name(source) / "ids.json").read_text(encoding="utf-8"))


# ---- Chroma ----------------------------------------------------------------


@pytest.fixture(scope="module")
def chroma(tmp_path_factory):
    """Open a copy of the Chroma store (opening it can write to it)."""
    if not (CHROMA_DB / "chroma.sqlite3").is_file():
        pytest.skip("no Chroma store in output/indexes/chroma_db; run python -m src.indexing.runner")
    chromadb = pytest.importorskip("chromadb")
    copy = tmp_path_factory.mktemp("chroma") / "chroma_db"
    shutil.copytree(CHROMA_DB, copy)
    return chromadb.PersistentClient(path=str(copy))


def test_chroma_has_the_eight_collections(chroma):
    expected = {collection_name(start, source) for start in CHROMA_COLLECTIONS.values() for source in SOURCES}
    assert {c.name for c in chroma.list_collections()} == expected


@pytest.mark.parametrize("variant", list(CHROMA_COLLECTIONS))
@pytest.mark.parametrize("source", SOURCES)
def test_each_chroma_collection_holds_exactly_the_saved_chunks(chroma, variant, source):
    collection = chroma.get_collection(collection_name(CHROMA_COLLECTIONS[variant], source))
    ids = saved_ids(CHROMA_FOLDERS[variant], source)
    assert collection.count() == len(ids)
    assert set(collection.get(include=[])["ids"]) == set(ids)


# ---- Qdrant ----------------------------------------------------------------


def qdrant_get(path):
    """GET a Qdrant REST path and return its result, or skip if the server is not running."""
    try:
        with urllib.request.urlopen(QDRANT_URL + path, timeout=2) as reply:
            return json.load(reply)["result"]
    except OSError:
        pytest.skip("Qdrant is not running at localhost:6333 (docker start qdrant)")


@pytest.mark.parametrize("source", SOURCES)
def test_each_qdrant_collection_holds_every_chunk_with_three_indexes(source):
    info = qdrant_get("/collections/" + collection_name(QDRANT_COLLECTION, source))
    assert info["points_count"] == len(saved_ids("plain_chunk", source))
    params = info["config"]["params"]
    assert {name: v["size"] for name, v in params["vectors"].items()} == {"text": 1024, "summary_questions": 1024}
    assert params["vectors"]["text"]["distance"] == "Cosine"
    assert params["sparse_vectors"]["keywords"]["modifier"] == "idf"
