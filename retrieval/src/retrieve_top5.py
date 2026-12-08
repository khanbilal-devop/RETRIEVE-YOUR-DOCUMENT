"""Find the top 5 chunks for every benchmark question and save them in one file.

The file is made on the laptop (Chroma runs here) and then taken to the cluster, where a model
reads it and writes the answers. The expected passages of the benchmark are saved too, for
scoring later. The answer model never sees them.

Run from the project root, with the Chroma server running:
    .venv/bin/python -m retrieval.src.retrieve_top5                       (searches plain_chunks)
    .venv/bin/python -m retrieval.src.retrieve_top5 plain_chunks_docling  (searches another collection)
The result goes to data/retrieval/company_filter/<collection>_filtered_top5.json.
"""

import csv
import json
import sys
from pathlib import Path

import chromadb

from embedding.src.embed_chunks import load_model

COLLECTION = "plain_chunks"      # which collection to search, unless another is named on the command line
TOP_K = 5                        # how many chunks to keep for each question
CHROMA_HOST = "localhost"
CHROMA_PORT = 8000
QUESTIONS_FILE = Path("data/dataset/datasets/evaluation_queries.csv")
OUT_FOLDER = Path("data/retrieval/company_filter")

# The question file and the chunks spell one company differently.
CHUNK_COMPANY = {"Cloudway 24": "CloudWay-24"}


def read_questions():
    """Read the benchmark questions. A question that appears twice for a company is kept once."""
    questions = []
    seen = set()
    with open(QUESTIONS_FILE, encoding="utf-8-sig") as file:
        rows = list(csv.reader(file))
    for company, qtype, question, facts in rows[1:]:           # rows[0] is the header line
        if (company, question) in seen:
            continue
        seen.add((company, question))
        questions.append({
            "id": "q" + str(len(questions) + 1).zfill(4),      # q0001, q0002, ...
            "company": company,
            "type": qtype,
            "question": question,
            "supporting_facts": json.loads(facts),             # the expected passages, for scoring
        })
    return questions


def main(collection_name=COLLECTION):
    name = collection_name + "_filtered"     # name of this run (the old unfiltered file stays as it is)
    out_file = OUT_FOLDER / (name + "_top5.json")
    questions = read_questions()
    print("questions:", len(questions))

    # Turn every question into a vector with BGE-M3 (the same model that made the chunk vectors).
    model = load_model()
    vectors = model.encode([q["question"] for q in questions], batch_size=32, normalize_embeddings=True)

    # Ask Chroma for the closest chunks, one question at a time, so each question gets its own
    # company filter. Chroma only compares the question with chunks of that company.
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = client.get_collection(collection_name, embedding_function=None)
    results = []
    for i, item in enumerate(questions):
        company = CHUNK_COMPANY.get(item["company"], item["company"])   # the name as the chunks have it
        results.append(collection.query(query_embeddings=[vectors[i].tolist()], n_results=TOP_K,
                                        where={"company": company},      # only this company's chunks
                                        include=["documents", "metadatas", "distances"]))

    for i, item in enumerate(questions):
        result = results[i]          # holds only this question, so its lists are at [0]
        item["retrieved"] = []
        for rank in range(TOP_K):
            meta = result["metadatas"][0][rank]
            found = {
                "rank": rank + 1,
                "chunk_id": result["ids"][0][rank],
                "distance": round(result["distances"][0][rank], 4),
                "company": meta["company"],
                "doc_key": meta["doc_key"],
                "path": meta["path"],
            }
            # Where the chunk sits: first_line/last_line (Markdown), first_page/last_page (PDF)
            # or first_position/last_position (DOCX).
            found.update({k: v for k, v in meta.items() if k.startswith(("first_", "last_"))})
            found["text"] = result["documents"][0][rank]
            item["retrieved"].append(found)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"collection": name, "top_k": TOP_K, "questions": questions},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("saved", len(questions), "questions to", out_file)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else COLLECTION)
