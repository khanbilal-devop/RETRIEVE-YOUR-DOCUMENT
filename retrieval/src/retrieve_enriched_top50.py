"""Find the top 50 chunks for every benchmark question from an enriched collection in Qdrant.

Three searches (text vector, summary + questions vector, keywords), merged with RRF,
and the 50 best chunks are saved. A reranker can read this file later and pick the best 5.

Run from the project root, with the Qdrant server running (docker start qdrant):
    .venv/bin/python -m retrieval.src.retrieve_enriched_top50                          (searches enriched_chunks)
    .venv/bin/python -m retrieval.src.retrieve_enriched_top50 enriched_chunks_docling  (searches another collection)
The result goes to data/retrieval/company_filter/<collection>_filtered_top50.json.
"""

import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType, SparseVector

from embedding.src.embed_chunks import load_model
from embedding.src.load_qdrant import COLLECTION, QDRANT_URL, load_bm25_model
from retrieval.src.retrieve_enriched_top5 import merge_with_rrf, search
from retrieval.src.retrieve_top5 import CHUNK_COMPANY, read_questions

TOP_K = 50           # how many chunks to keep for each question
OUT_FOLDER = Path("data/retrieval/company_filter")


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


def main(collection=COLLECTION):
    name = collection + "_filtered"   # name of this run (the earlier unfiltered file stays as it is)
    out_file = OUT_FOLDER / (name + "_top50.json")
    questions = read_questions()
    print("collection:", collection, "| questions:", len(questions))

    # Question vectors for the two normal indexes.
    model = load_model()
    vectors = model.encode([q["question"] for q in questions], batch_size=32, normalize_embeddings=True)

    bm25 = load_bm25_model()
    client = QdrantClient(url=QDRANT_URL)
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


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else COLLECTION)
