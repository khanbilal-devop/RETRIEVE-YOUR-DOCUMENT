"""Rerank the top 50 chunks of every question and keep the best 5.

Reads output/retrieval/<source>/enriched_chunks_top50.json (made by retrieve_top50.py in this folder)
and writes enriched_chunks_reranked_top5.json next to it.
The reranker reads the question together with one chunk and gives a relevance score.
No Qdrant and no embedding model are needed here, only the reranker.

It saves its work every 50 questions. If you stop it, run it again and it continues.

Run from the project root:
    .venv/bin/python -m src.retrieval.enriched.rerank_top5                          (enriched_chunks)
    .venv/bin/python -m src.retrieval.enriched.rerank_top5 enriched_chunks_docling  (another collection)
"""

import json
import os
import sys

import torch
from tqdm import tqdm

from src.config.config import load_config, path_setting
from src.config.constants import MODELS_DIR
from src.retrieval.common import pick_collection, retrieval_file

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
# The exact model version (a commit of its Hugging Face repository), so every run uses the same weights.
RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
COLLECTION = "enriched_chunks"   # the Markdown collection, unless another is named on the command line
TOP_K = 5            # how many chunks to keep for each question
BATCH_SIZE = 16      # how many pairs the reranker reads at the same time
MAX_LENGTH = 2048    # longest question + chunk the reranker reads (tokens)
PAD_TO = 64          # pad every batch to a multiple of this, so the GPU sees only a few shapes
SAVE_EVERY = 50      # save the work so far after this many questions


def file_names(collection):
    """The files of one run: the top 50 it reads, its name, the top 5 it writes, and the partial file."""
    name = collection + "_reranked"
    in_file = retrieval_file(collection, "top50")
    out_file = retrieval_file(collection, "reranked_top5")
    partial_file = retrieval_file(collection, "reranked_top5.partial")
    return in_file, name, out_file, partial_file


def load_reranker():
    """Load the reranker from the project's own models folder (the same folder as BGE-M3)."""
    # These two lines must come BEFORE the library is imported below.
    os.environ["HF_HOME"] = str(path_setting(load_config(), MODELS_DIR))
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"   # mps = the Mac's GPU
    # Full precision (float32): the most exact scores. It uses more memory than float16.
    dtype = torch.float32
    print("device:", device, "|", dtype)
    tokenizer = AutoTokenizer.from_pretrained(RERANKER_NAME, revision=RERANKER_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(RERANKER_NAME, revision=RERANKER_REVISION, dtype=dtype)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def score_pairs(tokenizer, model, device, question, texts):
    """Give every text a relevance score for the question. Returns a list in the same order."""
    # Sort by length so that texts of a similar length share a batch (less padding).
    lengths = [len(tokenizer(question, t, truncation=True, max_length=MAX_LENGTH)["input_ids"]) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])

    scores = [0.0] * len(texts)
    for start in range(0, len(order), BATCH_SIZE):
        ids = order[start:start + BATCH_SIZE]
        batch = tokenizer([question] * len(ids), [texts[i] for i in ids],
                          padding=True, pad_to_multiple_of=PAD_TO,
                          truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
        with torch.no_grad():                                  # we only read, no training
            logits = model(**batch).logits.view(-1).float().cpu().tolist()
        for i, value in zip(ids, logits):
            scores[i] = value
    return scores


def read_top50(in_file):
    """The questions and their 50 chunks, or stop with a message that names the file and the fault."""
    if not in_file.is_file():
        raise SystemExit(f"error: {in_file} not found. Run python -m src.retrieval.enriched.retrieve_top50 first.")
    try:
        data = json.loads(in_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"error: {in_file} is not valid JSON ({error})")
    questions = data.get("questions") if isinstance(data, dict) else None
    if not questions:
        raise SystemExit(f"error: {in_file} has no questions")
    for item in questions:
        if not item.get("retrieved"):
            raise SystemExit(f"error: {in_file}: question {item.get('id')} has no retrieved chunks")
    return questions


def main(collection=COLLECTION):
    in_file, name, out_file, partial_file = file_names(collection)
    questions = read_top50(in_file)
    print("reading", in_file)

    # Continue from an earlier run if there is a partial file.
    done = {}
    if partial_file.exists():
        done = json.loads(partial_file.read_text(encoding="utf-8"))
        print("continuing:", len(done), "questions already done")

    tokenizer, model, device = load_reranker()

    todo = [q for q in questions if q["id"] not in done]
    for count, item in enumerate(tqdm(todo, desc="reranking", unit="question")):
        candidates = item["retrieved"]                          # the 50 chunks
        texts = [c["path"] + "\n" + c["text"] for c in candidates]
        scores = score_pairs(tokenizer, model, device, item["question"], texts)

        # Stop if a score is broken (not a number).
        if any(s != s or s in (float("inf"), float("-inf")) for s in scores):
            raise SystemExit("A score is not a number (" + item["id"] + "). Stopping.")

        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        best = []
        for rank, i in enumerate(order[:TOP_K]):
            chunk = dict(candidates[i])
            chunk["rrf_position"] = chunk["rank"]               # where the merge had put it
            chunk["rank"] = rank + 1
            chunk["rerank_score"] = round(scores[i], 4)
            best.append(chunk)
        done[item["id"]] = best

        if (count + 1) % SAVE_EVERY == 0:
            partial_file.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")

    # Write the final file in the original question order.
    for item in questions:
        item["retrieved"] = done[item["id"]]
    out_file.write_text(json.dumps({"collection": name, "top_k": TOP_K, "questions": questions},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if partial_file.exists():
        partial_file.unlink()
    print("saved", len(questions), "questions to", out_file)


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    main(pick_collection(sys.argv, COLLECTION))
