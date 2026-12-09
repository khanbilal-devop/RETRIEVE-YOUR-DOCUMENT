# Check the completeness labels against the batches and count: how many questions have the top 5 chunks complete / partial / missing.
# Run from the project folder:  python3 experiments/retrieval/completeness/tally.py md_plain   (or docx_plain, pymupdf_plain, docling_plain, md_path, docx_path, pymupdf_path, docling_path)
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import sys
BASE = Path(__file__).resolve().parent
SOURCES = {
    "md_plain": "plain_chunks_filtered_top5.json",
    "docx_plain": "plain_chunks_docx_filtered_top5.json",
    "pymupdf_plain": "plain_chunks_pymupdf_filtered_top5.json",
    "docling_plain": "plain_chunks_docling_filtered_top5.json",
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
    raise SystemExit("usage: tally.py " + " | ".join(SOURCES))
HERE = BASE / sys.argv[1]                                   # the folder with this source's batches and labels
SOURCE = BASE.parents[2] / "data/retrieval/company_filter" / SOURCES[sys.argv[1]]
questions = {q["id"]: q for q in json.loads(SOURCE.read_text(encoding="utf-8"))["questions"]}
key = json.loads((HERE / "key.json").read_text())["batches"]
OK = {"full", "part", "none"}

main, repeat = {}, {}          # question -> {P1: label, ...}
problems = []
auto_path = HERE / "auto_labels.json"       # with-path runs: passages the script labelled "full"
auto = json.loads(auto_path.read_text()) if auto_path.exists() else {}
for b in key:
    n = b["batch"]
    path = HERE / f"labels_{n}.json"
    if not path.exists():
        problems.append(f"batch {n}: no labels file"); continue
    labels = json.loads(path.read_text())
    expected = set(b["new"]) | set(b["repeat"])
    if set(labels) != expected:
        problems.append(f"batch {n}: questions differ (missing {sorted(expected - set(labels))[:3]}, extra {sorted(set(labels) - expected)[:3]})")
    for qid, facts in labels.items():
        want = {f"P{i}" for i in range(1, len(questions[qid]["supporting_facts"]) + 1)}
        if b.get("judge"):                                   # only some passages were shown to the judge
            want = set(b["judge"][qid])
        if set(facts) != want:
            problems.append(f"{qid} (batch {n}): passages {sorted(facts)} instead of {sorted(want)}")
        if any(v not in OK for v in facts.values()):
            problems.append(f"{qid} (batch {n}): bad label {facts}")
        (main if qid in b["new"] else repeat)[qid] = {**auto.get(qid, {}), **facts}   # add the script's labels
# questions that never went to the judge: every passage labelled by script
for qid in questions:
    if qid not in main and qid in auto and len(auto[qid]) == len(questions[qid]["supporting_facts"]):
        main[qid] = dict(auto[qid])
main = {qid: dict(sorted(f.items(), key=lambda kv: int(kv[0][1:]))) for qid, f in main.items()}
print("problems:", len(problems)); [print("  ", p) for p in problems[:20]]

def verdict(facts):
    v = list(facts.values())
    if all(x == "full" for x in v): return "complete"
    if all(x == "none" for x in v): return "missing"
    return "partial"

res = {qid: verdict(f) for qid, f in main.items()}
print("questions labelled:", len(res), "of", len(questions))
c = Counter(res.values()); n = len(res)
print("overall:", {k: f"{c[k]} ({100*c[k]/n:.1f}%)" for k in ("complete", "partial", "missing")})

# repeats: same question judged twice
if not repeat:
    print("repeat check: none (dropped to save tokens)")
same_q = sum(verdict(repeat[q]) == res[q] for q in repeat)
same_p = sum(repeat[q][p] == main[q][p] for q in repeat for p in repeat[q] if p in main[q])
tot_p = sum(len(repeat[q]) for q in repeat)
if repeat: print(f"repeat check: same verdict {same_q} of {len(repeat)} questions; same passage label {same_p} of {tot_p}")

# passages
pc = Counter(v for f in main.values() for v in f.values()); tp = sum(pc.values())
print("passages:", {k: f"{pc[k]} ({100*pc[k]/tp:.1f}%)" for k in ("full", "part", "none")})

def table(title, groupkey):
    g = defaultdict(Counter)
    for qid, v in res.items(): g[groupkey(questions[qid])][v] += 1
    print(f"\nby {title}:   n   complete  partial  missing")
    for k, cc in sorted(g.items(), key=lambda kv: -sum(kv[1].values())):
        t = sum(cc.values()); print(f"  {k:22}{t:5}  {100*cc['complete']/t:7.1f}% {100*cc['partial']/t:7.1f}% {100*cc['missing']/t:7.1f}%")
table("company", lambda q: q["company"])
table("question type", lambda q: q["type"])
table("number of supporting facts (1, 2, 3+)", lambda q: min(len(q["supporting_facts"]), 3))
json.dump({"questions": res, "main": main, "repeat": repeat}, open(HERE / "results.json", "w"), indent=1)
