"""Find the top 50 chunks for every benchmark question from an enriched collection in Qdrant.

Three searches (text vector, summary + questions vector, keywords), merged with RRF,
and the 50 best chunks are saved. A reranker can read this file later and pick the best 5.

Run from the project root, with the Qdrant server running (docker start qdrant):
    .venv/bin/python -m src.retrieval.enriched.retrieve_top50                          (searches enriched_chunks)
    .venv/bin/python -m src.retrieval.enriched.retrieve_top50 enriched_chunks_docling  (searches another collection)
The result goes to output/retrieval/<source>/enriched_chunks_top50.json.
"""

import json
import sys

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, PayloadSchemaType, SparseVector

from src.embedding.embed_chunks import load_model
from src.indexing.load_qdrant import COLLECTION, QDRANT_URL, load_bm25_model
from src.retrieval.common import CHUNK_COMPANY, pick_collection, read_questions, retrieval_file

TOP_K = 50           # how many chunks to keep for each question
LIST_SIZE = 100      # how many chunks each search keeps before the merge
RRF_K = 60           # the usual RRF constant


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


def make_found(rank, chunk_id, points, payload, found_in):
    """One retrieved chunk, as it is saved in the file."""
    found = {
        "rank": rank,
        "chunk_id": chunk_id,
        "rrf_points": round(points, 5),
        "found_in": found_in,                              # which index found it, at which rank
        "company": payload["company"],
        "doc_key": " | ".join(payload["doc_key"]),         # a list in Qdrant, text for the answer step
        "path": payload["path"],
    }
    # Where the chunk sits: first_line/last_line (Markdown), first_page/last_page (PDF)
    # or first_position/last_position (DOCX).
    found.update({k: v for k, v in payload.items() if k.startswith(("first_", "last_"))})
    found["text"] = payload["text"]
    return found


def open_qdrant_collection(collection):
    """Connect to the Qdrant server and check the collection is there, or stop with a message that says why."""
    client = QdrantClient(url=QDRANT_URL)
    try:
        exists = client.collection_exists(collection)
    except Exception as error:
        raise SystemExit(f"error: cannot reach Qdrant at {QDRANT_URL} ({error}). Start it: docker start qdrant")
    if not exists:
        raise SystemExit(f"error: Qdrant has no collection {collection}. Build it: python -m src.indexing.runner --store qdrant")
    return client


def main(collection=COLLECTION):
    name = collection                 # name of this run
    out_file = retrieval_file(collection, "top50")
    questions = read_questions()
    print("collection:", collection, "| questions:", len(questions))

    # Check the server and the collection first, so a problem stops before the models load.
    client = open_qdrant_collection(collection)

    # Question vectors for the two normal indexes.
    model = load_model()
    vectors = model.encode([q["question"] for q in questions], batch_size=32, normalize_embeddings=True)

    bm25 = load_bm25_model()
    # A small lookup list on "company" so the company filter is fast (safe to run again).
    client.create_payload_index(collection, field_name="company", field_schema=PayloadSchemaType.KEYWORD)

    for n, item in enumerate(questions):
        company = CHUNK_COMPANY.get(item["company"], item["company"])    # the name as the chunks have it
        keyword_query = list(bm25.query_embed(item["question"]))[0]
        keyword_vector = SparseVector(indices=keyword_query.indices.tolist(), values=keyword_query.values.tolist())
        lists = {
            "text": search(client, "text", vectors[n].tolist(), company, collection),
            "summary_questions": search(client, "summary_questions", vectors[n].tolist(), company, collection),
            "keywords": search(client, "keywords", keyword_vector, company, collection),
        }
        merged = merge_with_rrf(lists)

        item["retrieved"] = []
        for rank, (chunk_id, points, payload, found_in) in enumerate(merged[:TOP_K]):
            item["retrieved"].append(make_found(rank + 1, chunk_id, points, payload, found_in))
        if (n + 1) % 200 == 0:
            print("done", n + 1, "of", len(questions), flush=True)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"collection": name, "top_k": TOP_K, "questions": questions},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("saved", len(questions), "questions to", out_file)


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    main(pick_collection(sys.argv, COLLECTION))
