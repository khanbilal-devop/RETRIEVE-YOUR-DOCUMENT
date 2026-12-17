"""The parts of retrieval that every chunk type uses.

- read_questions(): the benchmark questions, each with its expected passages (for scoring later;
  the answer model never sees them).
- CHUNK_COMPANY: one company is spelled differently in the question file and in the chunks.
- retrieve_chroma_top5(): the top 5 chunks of every question from one Chroma collection, searched
  inside the question's own company. The plain and with-path chunk types both use it:
  src/retrieval/plain/retrieve_top5.py and src/retrieval/with_path/retrieve_top5.py.

The result goes to output/retrieval/<source>/<chunk type>_top5.json (see retrieval_file). It is made on
the laptop (Chroma runs here) and then taken to the cluster, where a model writes the answers.
"""

import csv
import json
import os
from pathlib import Path

import chromadb

from src.config.config import load_config, path_setting
from src.config.constants import RETRIEVAL_DIR

from src.embedding.embed_chunks import SOURCES, load_model
from src.indexing.runner import collection_name

TOP_K = 5                        # how many chunks to keep for each question
# Where the Chroma server runs. CHROMA_HOST and CHROMA_PORT change it (Docker runs Chroma in its own container).
CHROMA_HOST = os.environ.get("CHROMA_HOST") or "localhost"
CHROMA_PORT = int(os.environ.get("CHROMA_PORT") or 8000)
QUESTIONS_FILE = Path("input/datasets/evaluation_queries.csv")
QUESTION_LIMIT = "QUESTION_LIMIT"   # environment variable: search only the first N questions

# The question file and the chunks spell one company differently.
CHUNK_COMPANY = {"Cloudway 24": "CloudWay-24"}


def read_questions(questions_file=QUESTIONS_FILE):
    """Read the benchmark questions. A question that appears twice for a company is kept once.
    Stops with a message that names the file and the line if the file is missing or a row is broken."""
    if not Path(questions_file).is_file():
        raise SystemExit(f"error: question file not found: {questions_file}. Clone the benchmark into input/ (see README).")
    with open(questions_file, encoding="utf-8-sig") as file:
        rows = list(csv.reader(file))

    questions = []
    seen = set()
    for line, row in enumerate(rows[1:], start=2):              # rows[0] is the header line
        if len(row) != 4:
            raise SystemExit(f"error: {questions_file}, line {line}: expected 4 columns "
                             f"(company, type, question, supporting facts), found {len(row)}")
        company, qtype, question, facts = row
        try:
            supporting_facts = json.loads(facts)                # the expected passages, for scoring
        except json.JSONDecodeError:
            raise SystemExit(f"error: {questions_file}, line {line}: the supporting facts are not valid JSON")
        if (company, question) in seen:
            continue
        seen.add((company, question))
        questions.append({
            "id": "q" + str(len(questions) + 1).zfill(4),      # q0001, q0002, ...
            "company": company,
            "type": qtype,
            "question": question,
            "supporting_facts": supporting_facts,
        })
    if not questions:
        raise SystemExit(f"error: {questions_file} has no questions")
    # QUESTION_LIMIT keeps only the first N questions (the pipeline sets it for a shorter run).
    limit = os.environ.get(QUESTION_LIMIT, "")
    if limit:
        if not limit.isdigit() or int(limit) == 0:
            raise SystemExit(f"error: {QUESTION_LIMIT} must be a whole number above 0, not {limit!r}")
        questions = questions[:int(limit)]
    return questions


def open_chroma_collection(collection_name):
    """Connect to the Chroma server and open one collection, or stop with a message that says why."""
    try:
        client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    except Exception as error:
        raise SystemExit(f"error: cannot reach Chroma at {CHROMA_HOST}:{CHROMA_PORT} ({error}). "
                         "Start it: chroma run --path output/indexes/chroma_db --port 8000")
    try:
        return client.get_collection(collection_name, embedding_function=None)
    except Exception as error:
        raise SystemExit(f"error: Chroma has no collection {collection_name} ({error}). "
                         "Build it: python -m src.indexing.runner --store chroma")


def retrieve_chroma_top5(collection_name):
    """Search one Chroma collection for every question and save the top 5 chunks of each."""
    name = collection_name                   # name of this run
    out_file = retrieval_file(collection_name, "top5")
    questions = read_questions()
    print("questions:", len(questions))

    # Open the collection first, so a missing server or collection stops before the model loads.
    collection = open_chroma_collection(collection_name)

    # Turn every question into a vector with BGE-M3 (the same model that made the chunk vectors).
    model = load_model()
    vectors = model.encode([q["question"] for q in questions], batch_size=32, normalize_embeddings=True)

    # Ask Chroma for the closest chunks, one question at a time, so each question gets its own
    # company filter. Chroma only compares the question with chunks of that company.
    results = []
    for i, item in enumerate(questions):
        company = CHUNK_COMPANY.get(item["company"], item["company"])   # the name as the chunks have it
        results.append(collection.query(query_embeddings=[vectors[i].tolist()], n_results=TOP_K,
                                        where={"company": company},      # only this company's chunks
                                        include=["documents", "metadatas", "distances"]))

    short = 0                        # questions whose company has fewer than TOP_K chunks
    for i, item in enumerate(questions):
        result = results[i]          # holds only this question, so its lists are at [0]
        item["retrieved"] = []
        found_count = len(result["ids"][0])
        if found_count < TOP_K:
            short += 1
        for rank in range(found_count):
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

    if short:
        print("questions with fewer than", TOP_K, "chunks found:", short)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"collection": name, "top_k": TOP_K, "questions": questions},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("saved", len(questions), "questions to", out_file)


def pick_collection(argv, start):
    """The collection named on the command line, or the Markdown one (start) if none is named.
    Only this chunk type's collections are accepted: start, start_docx, start_pymupdf, start_docling."""
    allowed = [collection_name(start, source) for source in SOURCES]
    chosen = argv[1] if len(argv) > 1 else start
    if chosen not in allowed:
        raise SystemExit(f"error: {chosen} is not a {start} collection. Use one of: {', '.join(allowed)}")
    return chosen


def retrieval_file(collection, ending):
    """Where one run is saved: output/retrieval/<source>/<collection without its source>_<ending>.json.
    plain_chunks_docx + top5 -> output/retrieval/docx/plain_chunks_top5.json
    enriched_chunks   + top50 -> output/retrieval/md/enriched_chunks_top50.json"""
    folder, base = "md", collection                     # the Markdown collection has no ending
    for short in ("docx", "pymupdf", "docling"):
        if collection.endswith("_" + short):
            folder, base = short, collection[:-len(short) - 1]
    return path_setting(load_config(), RETRIEVAL_DIR) / folder / (base + "_" + ending + ".json")
