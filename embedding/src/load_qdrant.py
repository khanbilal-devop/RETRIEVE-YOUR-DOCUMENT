"""Load the enriched chunks into one collection of the running Qdrant server.

One record per chunk. Each record has:
  vector "text"               the plain chunk vector (embedding/plain_chunk)
  vector "summary_questions"  the summary + questions vector (embedding/enriched_chunk/summary_questions)
  sparse vector "keywords"    word counts of the keywords and related words (BM25)
  payload                     the original chunk text and its simple fields

Start the server first:  docker start qdrant
"""

import json
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, Modifier, PointStruct, SparseVector, SparseVectorParams, VectorParams,
)

from config.src.config import load_config, path_setting
from config.src.constants import MODELS_DIR
from embedding.src.embed_chunks import read_chunks

QDRANT_URL = "http://localhost:6333"
COLLECTION = "enriched_chunks"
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
    lines = [location["line"] for location in chunk["locations"]]
    return {
        "chunk_id": chunk["id"],
        "text": chunk["text"],
        "company": chunk["company"],
        "path": chunk["path"],
        "doc_key": chunk["doc_key"],
        "format": chunk["format"],
        "first_line": min(lines),
        "last_line": max(lines),
        "locations": chunk["locations"],
    }


def load_bm25_model():
    """The tool that turns words into BM25 word counts. Its files are kept in embedding/models."""
    from fastembed import SparseTextEmbedding
    cache = path_setting(load_config(), MODELS_DIR) / "fastembed"
    return SparseTextEmbedding("Qdrant/bm25", cache_dir=str(cache))


def load_enriched(text_folder, summary_folder):
    """Create the collection (fresh) and fill it."""
    text_folder = Path(text_folder)
    summary_folder = Path(summary_folder)

    # The two vector sets must be in the same chunk order.
    ids = json.loads((text_folder / "ids.json").read_text(encoding="utf-8"))
    ids2 = json.loads((summary_folder / "ids.json").read_text(encoding="utf-8"))
    if ids != ids2:
        raise SystemExit("The two vector sets are not in the same order. Stopping.")
    text_vectors = np.load(text_folder / "vectors.npy")
    summary_vectors = np.load(summary_folder / "vectors.npy")

    chunks = {}
    for chunk in read_chunks(None):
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
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
        print("deleted the old collection:", COLLECTION)

    # Two normal vectors (cosine) and one keyword vector. IDF = rare words count more (BM25).
    client.create_collection(
        collection_name=COLLECTION,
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
        client.upsert(collection_name=COLLECTION, points=points)
        print("added", end, "of", len(ids))

    # Check 1: the server holds as many records as we sent.
    count = client.count(collection_name=COLLECTION).count
    print("records in the collection:", count)
    if count != len(ids):
        raise SystemExit("The count does not match. Something went wrong.")

    # Check 2: ask with the first text vector. The closest record must be the first chunk itself.
    answer = client.query_points(collection_name=COLLECTION, query=text_vectors[0].tolist(),
                                 using="text", limit=1, with_payload=True)
    first = answer.points[0].payload["chunk_id"]
    print("self-check (text vector):", "ok" if first == ids[0] else "FAILED")

    # Check 3: a keyword question. Show what the keyword index finds.
    question = list(bm25.query_embed("AI chatbot Zia"))[0]
    answer = client.query_points(collection_name=COLLECTION,
                                 query=SparseVector(indices=question.indices.tolist(), values=question.values.tolist()),
                                 using="keywords", limit=3, with_payload=True)
    print("keyword check, 'AI chatbot Zia':")
    for point in answer.points:
        print("  ", round(point.score, 2), point.payload["path"])
