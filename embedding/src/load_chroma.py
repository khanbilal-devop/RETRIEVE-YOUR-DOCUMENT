"""Load saved vectors into a collection of the running Chroma server.

One collection holds one variant. Each record has:
  id         the chunk id
  embedding  the 1024 numbers from vectors.npy
  document   the original chunk text
  metadata   the simple fields of the chunk (see make_metadata)

The small run_load.py in each sub-folder calls load_variant() with its own folder and name.
Start the server first:  .venv/bin/chroma run --path data/chroma_db --port 8000
"""

import json
from pathlib import Path

import chromadb
import numpy as np

from embedding.src.embed_chunks import read_chunks

CHROMA_HOST = "localhost"
CHROMA_PORT = 8000
BATCH_SIZE = 500   # how many records are sent to the server at a time


def where_key(chunk):
    """What a location counts in: "line" for Markdown, "page" for PDF, "position" for DOCX."""
    for key in ("line", "page", "position"):
        if key in chunk["locations"][0]:
            return key
    raise ValueError("a location with no line, page or position: " + chunk["id"])


def make_metadata(chunk):
    """The simple fields of a chunk. Chroma accepts only text, numbers and true/false here."""
    key = where_key(chunk)
    places = [location[key] for location in chunk["locations"]]
    metadata = {
        "company": chunk["company"],
        "path": chunk["path"],
        "doc_key": " | ".join(chunk["doc_key"]),                       # a list, joined into text
        "format": chunk["format"],
        "first_" + key: min(places),                                   # first_line, first_page or first_position
        "last_" + key: max(places),
        "locations": json.dumps(chunk["locations"], ensure_ascii=False),   # the full list, as text
    }
    if chunk.get("parser"):
        metadata["parser"] = chunk["parser"]                           # pymupdf or docling, for a PDF
    return metadata


def load_variant(vector_folder, collection_name, host=CHROMA_HOST, port=CHROMA_PORT, source=None):
    """Create the collection (fresh) and fill it with the vectors saved in vector_folder.
    source = which chunks the vectors belong to (None = the Markdown ones, see read_chunks)."""
    vector_folder = Path(vector_folder)
    vectors = np.load(vector_folder / "vectors.npy")
    ids = json.loads((vector_folder / "ids.json").read_text(encoding="utf-8"))
    if len(ids) != len(vectors):
        raise SystemExit("ids.json and vectors.npy do not have the same length. Stopping.")

    # Find every chunk by its id, so we can give each vector its text and metadata.
    chunks = {}
    for chunk in read_chunks(None, source):
        chunks[chunk["id"]] = chunk
    missing = [chunk_id for chunk_id in ids if chunk_id not in chunks]
    if missing:
        raise SystemExit(str(len(missing)) + " ids have no chunk. Stopping.")

    client = chromadb.HttpClient(host=host, port=port)

    # Start clean: if the collection exists, delete it, so a second run does not double the data.
    for old in client.list_collections():
        if old.name == collection_name:
            client.delete_collection(collection_name)
            print("deleted the old collection:", collection_name)

    # cosine = how closeness is measured. embedding_function=None = we bring our own vectors.
    collection = client.create_collection(
        name=collection_name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )

    # Add the records in batches.
    for start in range(0, len(ids), BATCH_SIZE):
        end = start + BATCH_SIZE
        batch_ids = ids[start:end]
        collection.add(
            ids=batch_ids,
            embeddings=vectors[start:end].tolist(),
            documents=[chunks[i]["text"] for i in batch_ids],
            metadatas=[make_metadata(chunks[i]) for i in batch_ids],
        )
        print("added", min(end, len(ids)), "of", len(ids))

    # Check 1: the server holds as many records as we sent.
    count = collection.count()
    print("records in the collection:", count)
    if count != len(ids):
        raise SystemExit("The count does not match. Something went wrong.")

    # Check 2: ask with the first vector. The closest record must be the first chunk itself.
    answer = collection.query(query_embeddings=[vectors[0].tolist()], n_results=1)
    print("self-check:", "ok" if answer["ids"][0][0] == ids[0] else "FAILED")
