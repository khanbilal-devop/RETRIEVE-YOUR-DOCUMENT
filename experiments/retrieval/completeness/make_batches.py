# Make the batches for the "are the top 5 chunks complete?" judge: plain chunks, all 1,071 questions.
# Each batch holds 20 questions. 2 questions of the previous batch are judged again (to check the judge is steady).
# Run from the project folder:  python3 experiments/retrieval/completeness/make_batches.py md_plain
# The name is one of md_plain, docx_plain, pymupdf_plain, docling_plain. It writes batch_N.txt and key.json
# into the folder with that name, next to this file.
import json
import random
import re
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                      # the project folder

# Which retrieval file each name reads (the plain chunks of one document source, with the company filter).
SOURCES = {
    "md_plain": "plain_chunks_filtered_top5.json",
    "docx_plain": "plain_chunks_docx_filtered_top5.json",
    "pymupdf_plain": "plain_chunks_pymupdf_filtered_top5.json",
    "docling_plain": "plain_chunks_docling_filtered_top5.json",
    # chunks with the section path: to save tokens, passages that the chunks quote almost word for word are labelled "full" by script (see below)
    "md_path": "chunks_with_path_filtered_top5.json",
    "docx_path": "chunks_with_path_docx_filtered_top5.json",
    "pymupdf_path": "chunks_with_path_pymupdf_filtered_top5.json",
    "docling_path": "chunks_with_path_docling_filtered_top5.json",
    # Enriched chunks (reranked top 5). The judge reads the original chunk text, not the summary or keywords.
    "md_enriched": "enriched_chunks_filtered_reranked_top5.json",
    "docx_enriched": "enriched_chunks_docx_filtered_reranked_top5.json",
    "pymupdf_enriched": "enriched_chunks_pymupdf_filtered_reranked_top5.json",
    "docling_enriched": "enriched_chunks_docling_filtered_reranked_top5.json",
}
if len(sys.argv) != 2 or sys.argv[1] not in SOURCES:
    raise SystemExit("usage: make_batches.py " + " | ".join(SOURCES))
NAME = sys.argv[1]
SOURCE = ROOT / "data/retrieval/company_filter" / SOURCES[NAME]
OUT = HERE / NAME
OUT.mkdir(exist_ok=True)
SAVE_TOKENS = NAME.endswith("_path")       # with-path runs: script pre-check, no repeated questions, bigger batches
PER_BATCH = 30 if SAVE_TOKENS else 20
REPEATS = 0 if SAVE_TOKENS else 2
SEED = 31
AUTO_FULL = 0.8                             # a passage is "full" by script when this share of its 3-word phrases is in the 5 chunks

questions = json.loads(SOURCE.read_text(encoding="utf-8"))["questions"]
random.seed(SEED)


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def phrases(w, n=3):
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def coverage(fact_text, chunk_texts):
    """Share of the passage's 3-word phrases that appear in the 5 chunks (1.0 = quoted word for word)."""
    fact_words = words(fact_text)
    if not fact_words:
        return 1.0
    chunk_words = []
    for text in chunk_texts:
        chunk_words += words(text) + ["|"]       # "|" stops a phrase from running across two chunks
    fact_phrases = phrases(fact_words)
    return len(fact_phrases & phrases(chunk_words)) / len(fact_phrases)


def show_question(q, only=None):
    """One question as the judge reads it: the question, the supporting facts, the 5 chunks as the answering model saw them."""
    lines = [f"QUESTION {q['id']}: {q['question']}", "EXPECTED PASSAGES:"]
    for n, fact in enumerate(q["supporting_facts"], 1):
        if only is not None and f"P{n}" not in only:
            continue                                  # this passage is already labelled by script
        lines.append(f"  [P{n}] (file: {fact['filename']}) {fact['text']}")
    lines.append(f"CHUNKS (top 5, in the order the answering model saw them):")
    for chunk in q["retrieved"]:
        lines.append(f"--- [{chunk['rank']}] Company: {chunk['company']} | Document: {chunk['doc_key']} | Section: {chunk['path']}")
        lines.append(chunk["text"])
    return "\n".join(lines)


by_id = {q["id"]: q for q in questions}
auto = {}                      # question -> {P1: "full", ...} for the passages labelled by script
todo = {}                      # question -> passages the judge still has to label
for q in questions:
    chunk_texts = [r["text"] for r in q["retrieved"]]
    for n, fact in enumerate(q["supporting_facts"], 1):
        if SAVE_TOKENS and coverage(fact["text"], chunk_texts) >= AUTO_FULL:
            auto.setdefault(q["id"], {})[f"P{n}"] = "full"
        else:
            todo.setdefault(q["id"], []).append(f"P{n}")
if SAVE_TOKENS:
    (OUT / "auto_labels.json").write_text(json.dumps(auto, indent=1), encoding="utf-8")
    questions = [q for q in questions if q["id"] in todo]  # questions with every passage labelled by script skip the judge
groups = [questions[i:i + PER_BATCH] for i in range(0, len(questions), PER_BATCH)]
key = {"batches": []}
for b, group in enumerate(groups, 1):
    ids = [q["id"] for q in group]
    repeat = []
    if b > 1:
        repeat = random.sample([q["id"] for q in groups[b - 2]], REPEATS)
    shown = ids + repeat
    random.shuffle(shown)                                   # the repeats are not at the end
    text = f"JUDGE BATCH {b}: {len(shown)} questions\n\n" + "\n\n======================================================================\n".join(show_question(by_id[i], set(todo[i]) if SAVE_TOKENS else None) for i in shown) + "\n"
    (OUT / f"batch_{b}.txt").write_text(text, encoding="utf-8")
    key["batches"].append({"batch": b, "new": ids, "repeat": repeat, "judge": {i: todo[i] for i in ids} if SAVE_TOKENS else None, "lines": text.count("\n")})
(OUT / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
print(len(groups), "batches,", len(questions), "questions for the judge")
if SAVE_TOKENS:
    print(len(auto), "questions have some passage labelled by script,", len(by_id) - len(todo), "have all of them")
