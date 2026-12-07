"""Find the top 50 chunks for every benchmark question from the enriched collection in Qdrant.

Three searches (text vector, summary + questions vector, keywords), merged with RRF,
and the 50 best chunks are saved. A reranker can read this file later and pick the best 5.

Run from the project root, with the Qdrant server running (docker start qdrant):
    .venv/bin/python -m retrieval.src.retrieve_enriched_top50
"""

import json
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType, SparseVector

from embedding.src.embed_chunks import load_model
from embedding.src.load_qdrant import COLLECTION, QDRANT_URL, load_bm25_model
from retrieval.src.retrieve_enriched_top5 import merge_with_rrf, search
from retrieval.src.retrieve_top5 import CHUNK_COMPANY, read_questions

TOP_K = 50           # how many chunks to keep for each question
NAME = COLLECTION + "_filtered"   # name of this run (the earlier unfiltered file stays as it is)
OUT_FILE = Path("data/retrieval/company_filter") / (NAME + "_top50.json")


def main():
    questions = read_questions()
    print("questions:", len(questions))

    # Question vectors for the two normal indexes.
    model = load_model()
    vectors = model.encode([q["question"] for q in questions], batch_size=32, normalize_embeddings=True)

    bm25 = load_bm25_model()
    client = QdrantClient(url=QDRANT_URL)
    # A small lookup list on "company" so the company filter is fast (safe to run again).
    client.create_payload_index(COLLECTION, field_name="company", field_schema=PayloadSchemaType.KEYWORD)

    for n, item in enumerate(questions):
        company = CHUNK_COMPANY.get(item["company"], item["company"])    # the name as the chunks have it
        keyword_query = list(bm25.query_embed(item["question"]))[0]
        lists = {
            "text": search(client, "text", vectors[n].tolist(), company),
            "summary_questions": search(client, "summary_questions", vectors[n].tolist(), company),
            "keywords": search(client, "keywords", SparseVector(indices=keyword_query.indices.tolist(),
                                                               values=keyword_query.values.tolist()), company),
        }
        merged = merge_with_rrf(lists)

        item["retrieved"] = []
        for rank, (chunk_id, points, payload, found_in) in enumerate(merged[:TOP_K]):
            item["retrieved"].append({
                "rank": rank + 1,
                "chunk_id": chunk_id,
                "rrf_points": round(points, 5),
                "found_in": found_in,
                "company": payload["company"],
                "doc_key": " | ".join(payload["doc_key"]),
                "path": payload["path"],
                "first_line": payload["first_line"],
                "last_line": payload["last_line"],
                "text": payload["text"],
            })
        if (n + 1) % 200 == 0:
            print("done", n + 1, "of", len(questions), flush=True)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps({"collection": NAME, "top_k": TOP_K, "questions": questions},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("saved", len(questions), "questions to", OUT_FILE)


if __name__ == "__main__":
    main()
