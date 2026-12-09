# Which model wins in which category, on ALL 1,071 questions (48 answer sets).
# Run:  python3 -I winners_by_category.py
#
# Labels come from two places:
#   rounds 1 to 4 (the first 100 questions, read with score_answers.py), and
#   round 5 (the other 971 questions, labels_1.json ... labels_101.json in round5/).
# The score of an answer is 1 (correct), 0.5 (partly), 0 (wrong or no answer).
# A model's score in a category = the average over its answer sets of that category and over the
# questions of that category, out of 100.
# Gap = winner minus runner-up; the 95% interval comes from a bootstrap over the questions.
# If the interval holds 0, the two are too close to call.
import json
import random
import sys
from pathlib import Path

JUDGE = Path("/Users/khanahmed/Documents/Projects/Retreive-your-doc/experiments/answering/judge_answers")
sys.path.insert(0, str(JUDGE))
import score_answers as sa          # the same functions that made scores.json

OUT = JUDGE / "winners_by_category.json"
DRAWS = 4000
SEED = 11
MODELS = ["Mistral 24B", "Qwen2.5-32B", "Qwen2.5-7B", "Qwen3-32B"]

# 1. Labels of the first 100 questions: answer set -> question id -> label.
by_set = sa.labels_by_set(sa.load_rounds())
first_100 = set(next(iter(by_set.values())))
print("rounds 1 to 4:", len(by_set), "answer sets,", len(first_100), "questions")

# 2. Labels of round 5.
key = json.load(open(JUDGE / "round5" / "key.json"))
questions = key["questions"]                   # question id -> company, type, answers, no_answer, ...
labels_of_batch = {}
for number in range(1, len(key["batches"]) + 1):
    labels_of_batch[number] = json.load(open(JUDGE / "round5" / f"labels_{number}.json"))


def check_labels(number, qid):
    """The judge's labels of one question in one batch; stop if one is missing or odd."""
    given = labels_of_batch[number].get(qid)
    if given is None:
        raise SystemExit(f"labels_{number}.json has no {qid}")
    for aid in questions[qid]["answers"]:
        if given.get(aid) not in sa.LABELS:
            raise SystemExit(f"labels_{number}.json has no good label for {qid} {aid}")
    return given


# 2a. New questions: the labels of the batch they are in.
new_questions = set()
for number, batch in enumerate(key["batches"], start=1):
    for qid in batch["new"]:
        new_questions.add(qid)
        given = check_labels(number, qid)
        for aid, names in questions[qid]["answers"].items():
            for name in names:
                by_set[name][qid] = given[aid]
# Questions with only "could not find" answers are not in any batch: every set is no_answer.
for qid, q in questions.items():
    if qid in first_100 or qid in new_questions:
        continue
    if q["answers"]:
        raise SystemExit(f"{qid} has answers to judge but is in no batch")
    new_questions.add(qid)
# The "could not find" answers of all new questions.
for qid in new_questions:
    for name in questions[qid]["no_answer"]:
        by_set[name][qid] = "no_answer"

# 2b. Checks on the judge: repeats and anchors.
same = total = 0
for number, batch in enumerate(key["batches"], start=1):
    qid = batch["repeat"]
    if qid:
        first_time = None
        for earlier, other in enumerate(key["batches"], start=1):
            if qid in other["new"]:
                first_time = earlier
        for aid in questions[qid]["answers"]:
            total += 1
            if check_labels(number, qid)[aid] == check_labels(first_time, qid)[aid]:
                same += 1
print("repeats: same label twice for %d of %d answers (%.1f%%)" % (same, total, 100 * same / total))
kept = {"correct": 0, "other": 0}
seen = {"correct": 0, "other": 0}
for number, batch in enumerate(key["batches"], start=1):
    qid = batch["anchor"]
    given = check_labels(number, qid)
    for aid, before in questions[qid]["label_before"].items():
        kind = "correct" if before == "correct" else "other"
        seen[kind] += 1
        if given[aid] == before:
            kept[kind] += 1
for kind in kept:
    print("anchors that were '%s' before: %d of %d kept" % (kind, kept[kind], seen[kind]))

# 3. Every answer set must have a label for every question.
all_ids = sorted(questions)
for name, labels in by_set.items():
    missing = [qid for qid in all_ids if qid not in labels]
    if missing:
        raise SystemExit(f"{name} has no label for {len(missing)} questions, e.g. {missing[:3]}")
print("all", len(by_set), "answer sets have all", len(all_ids), "questions")

# 4. The answer sets, with their format, model and chunk type.
sets = []
for name in by_set:
    doc_type, model_folder, collection = name.split("/")
    sets.append({"name": name, "format": doc_type, "model": sa.MODEL_NAMES[model_folder],
                 "chunks": sa.chunk_type(collection)})


def question_scores(model, wanted_sets, qids):
    """The average score of a model on each question, over the wanted answer sets."""
    out = {}
    for qid in qids:
        total = 0.0
        count = 0
        for s in wanted_sets:
            if s["model"] == model:
                total += sa.POINTS[by_set[s["name"]][qid]]
                count += 1
        out[qid] = total / count
    return out


def bootstrap_gap(first, second, qids):
    """Mean of (first - second) over the questions, in points out of 100, with a 95% interval."""
    rng = random.Random(SEED)
    gaps = [100 * (first[qid] - second[qid]) for qid in qids]
    means = []
    for _ in range(DRAWS):
        means.append(sum(rng.choices(gaps, k=len(gaps))) / len(gaps))
    means.sort()
    return sum(gaps) / len(gaps), means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS)]


def judge_category(label, wanted_sets, qids):
    """Score the four models in one category and say who wins."""
    scores = {}
    per_question = {}
    for m in MODELS:
        per_question[m] = question_scores(m, wanted_sets, qids)
        scores[m] = 100 * sum(per_question[m].values()) / len(qids)
    ranked = sorted(MODELS, key=lambda m: scores[m], reverse=True)
    best, second = ranked[0], ranked[1]
    gap, low, high = bootstrap_gap(per_question[best], per_question[second], qids)
    return {"category": label, "questions": len(qids), "scores": {m: round(scores[m], 1) for m in MODELS},
            "winner": best, "runner_up": second, "gap": round(gap, 1), "low": round(low, 1),
            "high": round(high, 1), "clear": low > 0}


def all_categories(qids):
    """Every category table, for the given questions."""
    results = {}
    results["overall"] = [judge_category("all", sets, qids)]
    results["by chunk type"] = [judge_category(c, [s for s in sets if s["chunks"] == c], qids)
                                for c in sa.CHUNK_TYPES]
    results["by format"] = [judge_category(f, [s for s in sets if s["format"] == f], qids)
                            for f in sa.DOC_TYPES]
    types = sorted(set(questions[q]["type"] for q in qids))
    results["by question type"] = [judge_category(t, sets, [q for q in qids if questions[q]["type"] == t])
                                   for t in types]
    companies = sorted(set(questions[q]["company"] for q in qids))
    results["by company"] = [judge_category(co, sets, [q for q in qids if questions[q]["company"] == co])
                             for co in companies]
    # The 12 (format, chunk type) cells: who has the top score in each.
    cells = []
    wins = {m: 0 for m in MODELS}
    for f in sa.DOC_TYPES:
        for c in sa.CHUNK_TYPES:
            cell = {}
            for s in sets:
                if s["format"] == f and s["chunks"] == c:
                    cell[s["model"]] = 100 * sum(sa.POINTS[by_set[s["name"]][q]] for q in qids) / len(qids)
            top = max(cell.values())
            for m in MODELS:
                if cell[m] == top:
                    wins[m] += 1
            cells.append({"format": f, "chunks": c, **{m: round(cell[m], 1) for m in MODELS}})
    results["cells"] = cells
    results["cell wins (ties count for each)"] = wins
    return results


def show(title, results):
    print("\n==== " + title + " ====")
    for group in ["overall", "by chunk type", "by format", "by question type", "by company"]:
        print("\n" + group)
        print("  %-24s %5s  %s  %-12s %s" % ("category", "n", "  ".join("%11s" % m for m in MODELS),
                                            "winner", "gap (95% interval)"))
        for r in results[group]:
            row = "  ".join("%11.1f" % r["scores"][m] for m in MODELS)
            print("  %-24s %5d  %s  %-12s %+.1f (%+.1f to %+.1f) %s" % (
                r["category"], r["questions"], row, r["winner"], r["gap"], r["low"], r["high"],
                "clear" if r["clear"] else "too close"))
    print("\ncells (format, chunks):")
    for cell in results["cells"]:
        print("  %-12s %-10s" % (cell["format"], cell["chunks"]), "  ".join("%11.1f" % cell[m] for m in MODELS))
    print("top score in a cell (ties count for each):", results["cell wins (ties count for each)"])


everything = {}
everything["all 1071 questions"] = all_categories(all_ids)
show("ALL %d QUESTIONS" % len(all_ids), everything["all 1071 questions"])
rest = sorted(new_questions)
everything["the other 971 questions"] = all_categories(rest)
show("THE OTHER %d QUESTIONS (not in the first 100)" % len(rest), everything["the other 971 questions"])

# 5. Label shares per model, and the score of each of the 48 answer sets.
print("\nlabel shares per model (all questions):")
for m in MODELS:
    counts = {l: 0 for l in sa.LABELS}
    for s in sets:
        if s["model"] == m:
            for qid in all_ids:
                counts[by_set[s["name"]][qid]] += 1
    n = sum(counts.values())
    print("  %-12s" % m, "  ".join("%s %.1f%%" % (l, 100 * counts[l] / n) for l in sa.LABELS))
print("\nthe 48 answer sets, best first:")
rows = []
for s in sets:
    score = 100 * sum(sa.POINTS[by_set[s["name"]][q]] for q in all_ids) / len(all_ids)
    rows.append((score, s))
for score, s in sorted(rows, key=lambda r: -r[0]):
    print("  %5.1f  %-12s %-12s %s" % (score, s["model"], s["format"], s["chunks"]))
everything["answer sets"] = [{"score": round(sc, 1), **s} for sc, s in rows]

open(OUT, "w").write(json.dumps(everything, indent=1))
print("\nwrote", OUT)
