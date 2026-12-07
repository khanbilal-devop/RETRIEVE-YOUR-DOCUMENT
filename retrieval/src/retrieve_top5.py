"""Find the top 5 chunks for every benchmark question and save them in one file.

The file is made on the laptop (Chroma runs here) and then taken to the cluster, where a model
reads it and writes the answers. The expected passages of the benchmark are saved too, for
scoring later. The answer model never sees them.

Run from the project root, with the Chroma server running:
    .venv/bin/python -m retrieval.src.retrieve_top5
"""

import csv
import json
from pathlib import Path

import chromadb

from embedding.src.embed_chunks import load_model

COLLECTION = "plain_chunks"      # which collection to search
NAME = COLLECTION + "_filtered"  # name of this run (the old unfiltered file stays as it is)
TOP_K = 5                        # how many chunks to keep for each question
CHROMA_HOST = "localhost"
CHROMA_PORT = 8000
QUESTIONS_FILE = Path("data/dataset/datasets/Dataset categories - queries_01122025.csv")
OUT_FILE = Path("data/retrieval/company_filter") / (NAME + "_top5.json")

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


def main():
    questions = read_questions()
    print("questions:", len(questions))

    # Turn every question into a vector with BGE-M3 (the same model that made the chunk vectors).
    model = load_model()
    vectors = model.encode([q["question"] for q in questions], batch_size=32, normalize_embeddings=True)

    # Ask Chroma for the closest chunks, one question at a time, so each question gets its own
    # company filter. Chroma only compares the question with chunks of that company.
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = client.get_collection(COLLECTION, embedding_function=None)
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
            item["retrieved"].append({
                "rank": rank + 1,
                "chunk_id": result["ids"][0][rank],
                "distance": round(result["distances"][0][rank], 4),
                "company": meta["company"],
                "doc_key": meta["doc_key"],
                "path": meta["path"],
                "first_line": meta["first_line"],
                "last_line": meta["last_line"],
                "text": result["documents"][0][rank],
            })

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps({"collection": NAME, "top_k": TOP_K, "questions": questions},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("saved", len(questions), "questions to", OUT_FILE)


if __name__ == "__main__":
    main()
