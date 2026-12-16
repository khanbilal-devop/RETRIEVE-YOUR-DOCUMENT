# Extra analyses of the judged answers (48 answer sets, 1,071 questions).
# Run:  python3 -I extra_analysis.py
import csv
import json
import sys
from pathlib import Path

JUDGE = Path("/Users/khanahmed/Documents/Projects/Retreive-your-doc/experiments/answering/judge_answers")
ANSWERS = Path(__file__).resolve().parents[3] / "output" / "answers"   # <repo>/output/answers
sys.path.insert(0, str(JUDGE))
import score_answers as sa

MODELS = ["Qwen3-32B", "Mistral 24B", "Qwen2.5-32B", "Qwen2.5-7B"]
SIZE = {"Qwen3-32B": 32, "Mistral 24B": 24, "Qwen2.5-32B": 32, "Qwen2.5-7B": 7}
OUT = str(JUDGE / "extra_analysis.json")
out = {}

# ---- Load all labels (same as winners_by_category.py) ----
by_set = sa.labels_by_set(sa.load_rounds())
first_100 = set(next(iter(by_set.values())))
key = json.load(open(JUDGE / "round5" / "key.json"))
questions = key["questions"]
labels_of_batch = {n: json.load(open(JUDGE / "round5" / f"labels_{n}.json")) for n in range(1, len(key["batches"]) + 1)}
new_questions = set()
for number, batch in enumerate(key["batches"], start=1):
    for qid in batch["new"]:
        new_questions.add(qid)
        for aid, names in questions[qid]["answers"].items():
            for name in names:
                by_set[name][qid] = labels_of_batch[number][qid][aid]
for qid, q in questions.items():
    if qid not in first_100:
        new_questions.add(qid)
        for name in q["no_answer"]:
            by_set[name][qid] = "no_answer"
ids = sorted(questions)
sets = []
for name in by_set:
    f, m, c = name.split("/")
    sets.append({"name": name, "format": f, "model": sa.MODEL_NAMES[m], "chunks": sa.chunk_type(c), "folder": m, "collection": c})
P = sa.POINTS


def avg(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def score(wanted, qids):
    """Score out of 100 of the wanted sets over the questions."""
    return 100 * avg(P[by_set[s["name"]][q]] for s in wanted for q in qids)


types_all = sorted(set(q["type"] for q in questions.values()))
big_types = [t for t in types_all if sum(1 for q in questions.values() if q["type"] == t) >= 30]
qs_of = {t: [q for q in ids if questions[q]["type"] == t] for t in big_types}
print("question types used (30 or more questions):", {t: len(qs_of[t]) for t in big_types})
print("(the other types have 1 question each and are left out)")


def show(title, rows, cols, fmt="%6.1f"):
    print("\n" + title)
    print("  %-22s" % "" + "".join("%12s" % c[:11] for c in cols))
    for name, vals in rows:
        print("  %-22s" % name + "".join(("%12.1f" % v) for v in vals))


# =============== 0. Question types x system variation ===============
print("\n\n######## 0. QUESTION TYPE x SYSTEM VARIATION ########")
out["types"] = {}
rows = [(m, [score([s for s in sets if s["model"] == m], qs_of[t]) for t in big_types]) for m in MODELS]
show("score by model and question type", rows, big_types)
rows = [(c, [score([s for s in sets if s["chunks"] == c], qs_of[t]) for t in big_types]) for c in sa.CHUNK_TYPES]
show("score by chunk type and question type (all four models)", rows, big_types)
rows = [(f, [score([s for s in sets if s["format"] == f], qs_of[t]) for t in big_types]) for f in sa.DOC_TYPES]
show("score by format and question type (all four models)", rows, big_types)
rows = []
for m in MODELS:
    for c in sa.CHUNK_TYPES:
        rows.append(("%s / %s" % (m, c), [score([s for s in sets if s["model"] == m and s["chunks"] == c], qs_of[t]) for t in big_types]))
show("score by model, chunk type and question type (4 formats averaged)", rows, big_types)
print("\nbest and worst of the 48 answer sets per question type:")
for t in big_types:
    ranked = sorted(sets, key=lambda s: -score([s], qs_of[t]))
    b, w = ranked[0], ranked[-1]
    print("  %-12s n=%3d  best %5.1f (%s, %s, %s)   worst %5.1f (%s, %s, %s)" % (
        t, len(qs_of[t]), score([b], qs_of[t]), b["model"], b["format"], b["chunks"],
        score([w], qs_of[t]), w["model"], w["format"], w["chunks"]))
    out["types"][t] = {"n": len(qs_of[t]), "all_48": {s["name"]: round(score([s], qs_of[t]), 1) for s in sets}}

# =============== 1. Answered-only accuracy ===============
print("\n\n######## 1. ANSWERED-ONLY ACCURACY ########")
# A question is 'answerable' if at least half of the 48 answer sets got it fully correct.
answerable = [q for q in ids if sum(1 for s in sets if by_set[s["name"]][q] == "correct") >= 24]
print("questions that at least half of the 48 sets got fully right (called answerable):", len(answerable), "of", len(ids))
print("\n  %-12s %10s %16s %18s %22s" % ("model", "answers", "score if answered", "wrong share if ans", "'not found' on answerable"))
out["answered_only"] = {}
for m in MODELS:
    mine = [s for s in sets if s["model"] == m]
    n = len(mine) * len(ids)
    labs = [by_set[s["name"]][q] for s in mine for q in ids]
    answered = [l for l in labs if l != "no_answer"]
    rate = 100 * len(answered) / n
    when = 100 * avg(P[l] for l in answered)
    wrong = 100 * sum(1 for l in answered if l == "wrong") / len(answered)
    lab_a = [by_set[s["name"]][q] for s in mine for q in answerable]
    false_nf = 100 * sum(1 for l in lab_a if l == "no_answer") / len(lab_a)
    print("  %-12s %9.1f%% %15.1f %17.1f%% %21.1f%%" % (m, rate, when, wrong, false_nf))
    out["answered_only"][m] = {"answer_rate": round(rate, 1), "score_when_answered": round(when, 1),
                               "wrong_share_when_answered": round(wrong, 1), "false_not_found_on_answerable": round(false_nf, 1)}
print("  (score if answered = points out of 100 counting only answers that were not 'not found')")

# =============== 2. Retrieval vs answering ===============
print("\n\n######## 2. RETRIEVAL vs ANSWERING (first 100 questions only) ########")
relevant = sa.chunk_labels()
q100 = sorted(first_100)
found = {}
for s in sets:
    found[s["name"]] = sa.right_chunk_found(s["name"], set(q100), relevant)
cover = {"yes": 0, "no": 0, "unknown": 0}
for s in sets:
    for q in q100:
        cover[found[s["name"]][q]] += 1
print("retrieval check over (answer set, question) pairs:", cover)
print("\n  %-12s %-9s %8s %10s %10s %14s %14s" % ("model", "chunks", "yes n", "score|yes", "no n", "score|no", "share of lost pts from no"))
out["retrieval"] = []
for m in MODELS:
    for c in sa.CHUNK_TYPES:
        mine = [s for s in sets if s["model"] == m and s["chunks"] == c]
        res = {"yes": [], "no": [], "unknown": []}
        for s in mine:
            for q in q100:
                res[found[s["name"]][q]].append(P[by_set[s["name"]][q]])
        lost_no = sum(1 - v for v in res["no"])
        lost_all = lost_no + sum(1 - v for v in res["yes"]) + sum(1 - v for v in res["unknown"])
        row = {"model": m, "chunks": c, "yes_n": len(res["yes"]), "score_yes": round(100 * avg(res["yes"]), 1),
               "no_n": len(res["no"]), "score_no": round(100 * avg(res["no"]), 1) if res["no"] else None,
               "lost_from_no_pct": round(100 * lost_no / lost_all, 1)}
        out["retrieval"].append(row)
        print("  %-12s %-9s %8d %10.1f %10d %14s %13.1f%%" % (m, c, row["yes_n"], row["score_yes"], row["no_n"],
              "%.1f" % row["score_no"] if row["score_no"] is not None else "-", row["lost_from_no_pct"]))

# =============== 3. Hard questions ===============
print("\n\n######## 3. HARD QUESTIONS ########")
none_ok = [q for q in ids if all(by_set[s["name"]][q] in ("wrong", "no_answer") for s in sets)]
print("questions where none of the 48 sets got even 'partly':", len(none_ok))
low = [q for q in ids if avg(P[by_set[s["name"]][q]] for s in sets) < 0.2]
print("questions with an average score under 0.2 over the 48 sets:", len(low), "(%.1f%% of all)" % (100 * len(low) / len(ids)))
from collections import Counter
print("  by type:", dict(Counter(questions[q]["type"] for q in low)))
print("  by company:", dict(Counter(questions[q]["company"] for q in low)))
print("  share of the questions of each type that are hard:",
      {t: round(100 * sum(1 for q in low if questions[q]["type"] == t) / len(qs_of[t]), 1) for t in big_types})
print("  examples:")
for q in low[:8]:
    print("    %s [%s, %s] %s" % (q, questions[q]["company"], questions[q]["type"], questions[q]["question"][:90]))
# which model gets a question: mean of its 12 sets >= 0.5
model_ok = {m: set(q for q in ids if avg(P[by_set[s["name"]][q]] for s in sets if s["model"] == m) >= 0.5) for m in MODELS}
print("\n  questions a model gets right (its 12 sets average 0.5 or more):", {m: len(model_ok[m]) for m in MODELS})
print("  questions ONLY this model gets right:", {m: len([q for q in model_ok[m] if all(q not in model_ok[o] for o in MODELS if o != m)]) for m in MODELS})
print("  questions that EVERY model gets right:", len(set.intersection(*model_ok.values())))
print("  questions NO model gets right:", len([q for q in ids if all(q not in model_ok[m] for m in MODELS)]))
out["hard"] = {"none_partly": len(none_ok), "avg_under_0.2": len(low),
               "model_ok": {m: len(model_ok[m]) for m in MODELS}}

# =============== 4. Cost vs score ===============
print("\n\n######## 4. COST vs SCORE ########")
logs = {}
for p in ANSWERS.glob("*/*/run_log.jsonl"):
    for line in open(p):
        r = json.loads(line)
        logs[(p.parts[-3], p.parts[-2], r["collection"])] = r        # the latest run of each wins
rows = {}
for s in sets:
    r = logs.get((s["format"], s["folder"], s["collection"]))
    if r:
        rows.setdefault(s["model"], []).append(r)
print("  %-12s %5s %5s %12s %14s %14s %10s" % ("model", "size", "runs", "gen sec/1071", "prompt tok/q", "new tok/q", "score"))
out["cost"] = {}
for m in MODELS:
    rs = rows.get(m, [])
    gs = avg(r["generate_seconds"] for r in rs)
    pt = avg(r["prompt_tokens"] / r["questions"] for r in rs)
    nt = avg(r["new_tokens"] / r["questions"] for r in rs)
    sc = score([s for s in sets if s["model"] == m], ids)
    print("  %-12s %4dB %5d %12.0f %14.0f %14.0f %10.1f   points per 100 gen-sec: %.1f" % (m, SIZE[m], len(rs), gs, pt, nt, sc, 100 * sc / gs if gs else float("nan")))
    out["cost"][m] = {"size_b": SIZE[m], "runs": len(rs), "gen_seconds": round(gs, 1), "prompt_tok_q": round(pt), "new_tok_q": round(nt), "score": round(sc, 1)}

# =============== 5. Pairwise win rate ===============
print("\n\n######## 5. PAIRWISE WIN RATE (same format and chunk type, every question) ########")
print("  %-26s %8s %8s %8s %18s" % ("A vs B", "A wins", "tie", "B wins", "A wins of non-ties"))
out["pairwise"] = {}
cells = [(f, c) for f in sa.DOC_TYPES for c in sa.CHUNK_TYPES]


def one(m, f, c):
    return [s for s in sets if s["model"] == m and s["format"] == f and s["chunks"] == c][0]["name"]


for i, a in enumerate(MODELS):
    for b in MODELS[i + 1:]:
        w = t = l = 0
        for f, c in cells:
            for q in ids:
                x, y = P[by_set[one(a, f, c)][q]], P[by_set[one(b, f, c)][q]]
                if x > y:
                    w += 1
                elif x < y:
                    l += 1
                else:
                    t += 1
        n = w + t + l
        print("  %-26s %7.1f%% %7.1f%% %7.1f%% %17.1f%%" % (a + " vs " + b, 100 * w / n, 100 * t / n, 100 * l / n, 100 * w / (w + l)))
        out["pairwise"][a + " vs " + b] = {"a_wins": round(100 * w / n, 1), "tie": round(100 * t / n, 1), "b_wins": round(100 * l / n, 1)}

open(OUT, "w").write(json.dumps(out, indent=1))
print("\nwrote", OUT)
