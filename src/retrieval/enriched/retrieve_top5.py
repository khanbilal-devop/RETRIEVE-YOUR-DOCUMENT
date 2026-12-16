"""Find the top 5 chunks for every benchmark question, using the three indexes of the enriched
collection in Qdrant, and save them in one file (same shape as the other top-5 files).

For each question:
  1. search the "text" vector, the "summary_questions" vector and the "keywords" index
     (each search keeps its top 100)
  2. merge the three lists with Reciprocal Rank Fusion (RRF)
  3. keep the 5 chunks with the most points

Run from the project root, with the Qdrant server running (docker start qdrant):
    .venv/bin/python -m src.retrieval.enriched.retrieve_top5

This is the older run without the company filter (data/retrieval/no_company_filter/). The files the
answers use come from retrieve_top50.py and then rerank_top5.py. Its search() and merge_with_rrf()
are used by retrieve_top50.py.
"""

import json
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, SparseVector

from src.embedding.embed_chunks import load_model
from src.indexing.load_qdrant import COLLECTION, QDRANT_URL, load_bm25_model
from src.retrieval.common import read_questions

TOP_K = 5            # how many chunks to keep for each question
LIST_SIZE = 100      # how many chunks each search keeps before the merge
RRF_K = 60           # the usual RRF constant
INDEXES = ["text", "summary_questions", "keywords"]
OUT_FILE = Path("data/retrieval/no_company_filter") / (COLLECTION + "_top5.json")


def search(client, index, query, company=None, collection=COLLECTION):
    """Ask one index for its top chunks. Returns a list of Qdrant points, best first.
    If a company is given, only the chunks of that company are compared with the question.
    collection = which Qdrant collection to search (the Markdown one unless another is given)."""
    only_company = None
    if company is not None:
        only_company = Filter(must=[FieldCondition(key="company", match=MatchValue(value=company))])
    result = client.query_points(collection_name=collection, query=query, using=index,
                                 query_filter=only_company, limit=LIST_SIZE, with_payload=True)
    return result.points


def merge_with_rrf(lists):
    """lists = {index name: points, best first}. Returns (chunk_id, points, payload, found_in), best first."""
    total = {}      # chunk id -> RRF points
    payloads = {}   # chunk id -> the stored chunk details
    found_in = {}   # chunk id -> {index name: rank}
    for index, points in lists.items():
        for position, point in enumerate(points):
            rank = position + 1
            chunk_id = point.payload["chunk_id"]
            total[chunk_id] = total.get(chunk_id, 0) + 1 / (RRF_K + rank)
            payloads[chunk_id] = point.payload
            found_in.setdefault(chunk_id, {})[index] = rank
    ordered = sorted(total, key=lambda chunk_id: total[chunk_id], reverse=True)
    return [(i, total[i], payloads[i], found_in[i]) for i in ordered]


def main():
    questions = read_questions()
    print("questions:", len(questions))

    # Question vectors for the two normal indexes (the same BGE-M3 that made the chunk vectors).
    model = load_model()
    vectors = model.encode([q["question"] for q in questions], batch_size=32, normalize_embeddings=True)

    bm25 = load_bm25_model()
    client = QdrantClient(url=QDRANT_URL)

    for n, item in enumerate(questions):
        keyword_query = list(bm25.query_embed(item["question"]))[0]
        lists = {
            "text": search(client, "text", vectors[n].tolist()),
            "summary_questions": search(client, "summary_questions", vectors[n].tolist()),
            "keywords": search(client, "keywords", SparseVector(indices=keyword_query.indices.tolist(),
                                                               values=keyword_query.values.tolist())),
        }
        merged = merge_with_rrf(lists)

        item["retrieved"] = []
        for rank, (chunk_id, points, payload, found_in) in enumerate(merged[:TOP_K]):
            item["retrieved"].append({
                "rank": rank + 1,
                "chunk_id": chunk_id,
                "rrf_points": round(points, 5),
                "found_in": found_in,                              # which index found it, at which rank
                "company": payload["company"],
                "doc_key": " | ".join(payload["doc_key"]),         # a list in Qdrant, text for the answer step
                "path": payload["path"],
                "first_line": payload["first_line"],
                "last_line": payload["last_line"],
                "text": payload["text"],
            })
        if (n + 1) % 200 == 0:
            print("done", n + 1, "of", len(questions))

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps({"collection": COLLECTION, "top_k": TOP_K, "questions": questions},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("saved", len(questions), "questions to", OUT_FILE)


if __name__ == "__main__":
    main()
