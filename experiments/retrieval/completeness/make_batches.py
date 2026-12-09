# Make the batches for the "are the top 5 chunks complete?" judge: plain chunks, all 1,071 questions.
# Each batch holds 20 questions. 2 questions of the previous batch are judged again (to check the judge is steady).
# Run from the project folder:  python3 experiments/retrieval/completeness/make_batches.py md_plain
# The name is one of md_plain, docx_plain, pymupdf_plain, docling_plain. It writes batch_N.txt and key.json
# into the folder with that name, next to this file.
import json
import random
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
PER_BATCH = 20
REPEATS = 2
SEED = 31

questions = json.loads(SOURCE.read_text(encoding="utf-8"))["questions"]
random.seed(SEED)


def show_question(q):
    """One question as the judge reads it: the question, the supporting facts, the 5 chunks as the answering model saw them."""
    lines = [f"QUESTION {q['id']}: {q['question']}", "EXPECTED PASSAGES:"]
    for n, fact in enumerate(q["supporting_facts"], 1):
        lines.append(f"  [P{n}] (file: {fact['filename']}) {fact['text']}")
    lines.append(f"CHUNKS (top 5, in the order the answering model saw them):")
    for chunk in q["retrieved"]:
        lines.append(f"--- [{chunk['rank']}] Company: {chunk['company']} | Document: {chunk['doc_key']} | Section: {chunk['path']}")
        lines.append(chunk["text"])
    return "\n".join(lines)


by_id = {q["id"]: q for q in questions}
groups = [questions[i:i + PER_BATCH] for i in range(0, len(questions), PER_BATCH)]
key = {"batches": []}
for b, group in enumerate(groups, 1):
    ids = [q["id"] for q in group]
    repeat = []
    if b > 1:
        repeat = random.sample([q["id"] for q in groups[b - 2]], REPEATS)
    shown = ids + repeat
    random.shuffle(shown)                                   # the repeats are not at the end
    text = f"JUDGE BATCH {b}: {len(shown)} questions\n\n" + "\n\n======================================================================\n".join(show_question(by_id[i]) for i in shown) + "\n"
    (OUT / f"batch_{b}.txt").write_text(text, encoding="utf-8")
    key["batches"].append({"batch": b, "new": ids, "repeat": repeat, "lines": text.count("\n")})
(OUT / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
print(len(groups), "batches,", len(questions), "questions")
