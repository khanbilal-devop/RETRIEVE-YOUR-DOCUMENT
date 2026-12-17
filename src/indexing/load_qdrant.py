"""Load the enriched chunks of one source into one collection of the running Qdrant server.

One record per chunk. Each record has:
  vector "text"               the plain chunk vector (output/embeddings/plain_chunk/<source>/)
  vector "summary_questions"  the summary + questions vector (output/embeddings/summary_questions/<source>/)
  sparse vector "keywords"    word counts of the keywords and related words (BM25)
  payload                     the original chunk text and its simple fields

The Markdown chunks go to the collection "enriched_chunks". The other sources get their own
collection (see src/indexing/runner.py).

Start the server first:  docker start qdrant
"""

import json
import os
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, Modifier, PointStruct, SparseVector, SparseVectorParams, VectorParams,
)

from src.config.config import load_config, path_setting
from src.config.constants import MODELS_DIR
from src.embedding.embed_chunks import read_chunks, where_key

# Where the Qdrant server runs. QDRANT_URL changes it (Docker runs Qdrant in its own container).
QDRANT_URL = os.environ.get("QDRANT_URL") or "http://localhost:6333"
COLLECTION = "enriched_chunks"   # the Markdown collection (the other sources add _docx, _pymupdf, _docling)
BATCH_SIZE = 200   # how many records are sent at a time


def make_uuid(chunk_id):
    """Qdrant ids must be a number or a UUID, so turn the chunk id into a UUID (same input, same UUID)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def make_keyword_text(chunk):
    """The keywords and the related words of a chunk, as one text."""
    e = chunk["enrichment"]
    words = list(e["keywords"]) + list(e["related_words"])
    return "\n".join(words)


def make_payload(chunk):
    """What we store next to the vectors. 'text' is the original chunk text the model will read."""
    key = where_key(chunk)                                   # line (Markdown), page (PDF) or position (DOCX)
    places = [location[key] for location in chunk["locations"]]
    payload = {
        "chunk_id": chunk["id"],
        "text": chunk["text"],
        "company": chunk["company"],
        "path": chunk["path"],
        "doc_key": chunk["doc_key"],
        "format": chunk["format"],
        "first_" + key: min(places),                         # first_line, first_page or first_position
        "last_" + key: max(places),
        "locations": chunk["locations"],
    }
    if chunk.get("parser"):
        payload["parser"] = chunk["parser"]                  # pymupdf or docling, for a PDF
    return payload


def load_bm25_model():
    """The tool that turns words into BM25 word counts. Its files are kept in libraries/embedding_models."""
    from fastembed import SparseTextEmbedding
    cache = path_setting(load_config(), MODELS_DIR) / "fastembed"
    return SparseTextEmbedding("Qdrant/bm25", cache_dir=str(cache))


def load_enriched(text_folder, summary_folder, collection=COLLECTION, source=None):
    """Create the collection (fresh) and fill it.
    source = which chunks the vectors belong to (None = the Markdown ones, see read_chunks)."""
    text_folder = Path(text_folder)
    summary_folder = Path(summary_folder)

    # The two vector sets must be in the same chunk order.
    ids = json.loads((text_folder / "ids.json").read_text(encoding="utf-8"))
    ids2 = json.loads((summary_folder / "ids.json").read_text(encoding="utf-8"))
    if ids != ids2:
        raise SystemExit("The two vector sets are not in the same order. Stopping.")
    text_vectors = np.load(text_folder / "vectors.npy")
    summary_vectors = np.load(summary_folder / "vectors.npy")
    # Every id needs one row in each vector set.
    if len(text_vectors) != len(ids) or len(summary_vectors) != len(ids):
        raise SystemExit("ids.json and vectors.npy do not have the same length. Stopping.")

    chunks = {}
    for chunk in read_chunks(None, source):
        chunks[chunk["id"]] = chunk
    missing = [i for i in ids if i not in chunks]
    if missing:
        raise SystemExit(str(len(missing)) + " ids have no chunk. Stopping.")

    # The keyword vectors: word ids and counts for every chunk.
    bm25 = load_bm25_model()
    keyword_texts = [make_keyword_text(chunks[i]) for i in ids]
    keyword_vectors = list(bm25.embed(keyword_texts))
    empty = sum(1 for t in keyword_texts if not t.strip())
    print("chunks with no keywords and no related words:", empty)

    client = QdrantClient(url=QDRANT_URL)

    # Start clean, so a second run does not double the data.
    if client.collection_exists(collection):
        client.delete_collection(collection)
        print("deleted the old collection:", collection)

    # Two normal vectors (cosine) and one keyword vector. IDF = rare words count more (BM25).
    client.create_collection(
        collection_name=collection,
        vectors_config={
            "text": VectorParams(size=text_vectors.shape[1], distance=Distance.COSINE),
            "summary_questions": VectorParams(size=summary_vectors.shape[1], distance=Distance.COSINE),
        },
        sparse_vectors_config={"keywords": SparseVectorParams(modifier=Modifier.IDF)},
    )

    # Add the records in batches.
    for start in range(0, len(ids), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(ids))
        points = []
        for n in range(start, end):
            keyword = keyword_vectors[n]
            points.append(PointStruct(
                id=make_uuid(ids[n]),
                vector={
                    "text": text_vectors[n].tolist(),
                    "summary_questions": summary_vectors[n].tolist(),
                    "keywords": SparseVector(indices=keyword.indices.tolist(), values=keyword.values.tolist()),
                },
                payload=make_payload(chunks[ids[n]]),
            ))
        client.upsert(collection_name=collection, points=points)
        print("added", end, "of", len(ids))

    # Check 1: the server holds as many records as we sent.
    count = client.count(collection_name=collection).count
    print("records in the collection:", count)
    if count != len(ids):
        raise SystemExit("The count does not match. Something went wrong.")

    # Check 2: ask with the first text vector. The closest record must be the first chunk itself.
    answer = client.query_points(collection_name=collection, query=text_vectors[0].tolist(),
                                 using="text", limit=1, with_payload=True)
    first = answer.points[0].payload["chunk_id"]
    print("self-check (text vector):", "ok" if first == ids[0] else "FAILED")

    # Check 3: a keyword question. Show what the keyword index finds.
    question = list(bm25.query_embed("AI chatbot Zia"))[0]
    answer = client.query_points(collection_name=collection,
                                 query=SparseVector(indices=question.indices.tolist(), values=question.values.tolist()),
                                 using="keywords", limit=3, with_payload=True)
    print("keyword check, 'AI chatbot Zia':")
    for point in answer.points:
        print("  ", round(point.score, 2), point.payload["path"])
