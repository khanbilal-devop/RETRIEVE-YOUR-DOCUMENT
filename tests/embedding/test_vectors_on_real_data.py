"""Check the committed vectors (output/embeddings/<variant>/<source>/) against the committed chunks.

For every variant and source: the files are there, one vector per chunk in the same order as the
enriched chunks, 1024 numbers each, scaled to length 1, and info.json agrees. Skips when the
folders are not there.
"""

import json

import numpy as np
import pytest

from src.embedding.embed_chunks import SOURCES, VARIANT_FOLDERS, read_chunks, vector_folder

CASES = [(variant, source) for variant in VARIANT_FOLDERS for source in SOURCES]
_ids = {}


def chunk_ids(source):
    """The chunk ids of one source, in the order the embedding reads them. Read once, then kept."""
    if source not in _ids:
        _ids[source] = [chunk["id"] for chunk in read_chunks(None, source)]
    return _ids[source]


@pytest.mark.parametrize("variant, source", CASES)
def test_the_vectors_match_the_chunks(variant, source):
    folder = vector_folder(variant, source)
    if not (folder / "vectors.npy").exists():
        pytest.skip(f"no vectors in {folder}")
    vectors = np.load(folder / "vectors.npy")
    ids = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))

    assert ids == chunk_ids(source)                                   # one vector per chunk, same order
    assert vectors.shape == (len(ids), 1024)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)   # normalized
    assert info["variant"] == variant and info["chunks"] == len(ids) and info["model"] == "BAAI/bge-m3"
    assert info.get("source", "md") == source


def test_there_are_no_vector_files_outside_the_layout():
    root = vector_folder("plain", "md").parents[1]
    expected = {vector_folder(v, s) for v, s in CASES}
    found = {f.parent for f in root.rglob("vectors.npy")}
    assert found <= expected, sorted(str(f) for f in found - expected)
