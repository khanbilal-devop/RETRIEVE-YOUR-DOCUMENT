# Make the batches for the "are the top 5 chunks complete?" judge: Markdown, plain chunks, all 1,071 questions.
# Each batch holds 20 questions. 2 questions of the previous batch are judged again (to check the judge is steady).
# Run: python3 make_batches.py     Writes batch_N.txt, prompt_N.txt and key.json in this folder.
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                      # the project folder
SOURCE = ROOT / "data/retrieval/company_filter/plain_chunks_filtered_top5.json"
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
    (HERE / f"batch_{b}.txt").write_text(text, encoding="utf-8")
    key["batches"].append({"batch": b, "new": ids, "repeat": repeat, "lines": text.count("\n")})
(HERE / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
print(len(groups), "batches,", len(questions), "questions")
