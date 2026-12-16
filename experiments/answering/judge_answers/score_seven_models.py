# Score all 7 answering models (84 answer sets) on all 1,071 questions, with the extra views.
# Run from the repo root:  python3 -I experiments/answering/judge_answers/score_seven_models.py > experiments/answering/judge_answers/seven_models_output.txt
#
# Where the labels come from:
#   48 old answer sets (Qwen3-32B, Mistral 24B, Qwen2.5-32B, Qwen2.5-7B):
#       rounds 1 to 4 (first 100 questions) and round 5 (other 971), as in winners_by_category.py
#   36 new answer sets (Qwen3-32B-FP8, Qwen3-30B-A3B, Qwen3-8B): round 6. A new answer is either
#       judged in a batch, or takes the label of a word-for-word identical old answer, or is the
#       exact "could not find" sentence (no_answer, no judge needed).
# Points: correct 1, partly 0.5, wrong 0, no answer 0. Scores are out of 100.
# 95% intervals: bootstrap over the questions (4,000 draws).
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

JUDGE = Path(__file__).resolve().parent                 # this folder: the rounds, score_answers.py, ...
ANSWERS = JUDGE.parents[2] / "output" / "answers"       # <repo>/output/answers
sys.path.insert(0, str(JUDGE))
import score_answers as sa            # labels of rounds 1 to 4, points, chunk types, retrieval check
import make_answer_batches as mb      # answer loading and text helpers

OUT = Path(__file__).resolve().parent / "seven_models.json"
DRAWS = 4000
SEED = 11
P = sa.POINTS

# Short names of the 7 model folders, and the order of the tables.
NAMES = dict(sa.MODEL_NAMES)
NAMES["Qwen3-32B-FP8"] = "Qwen3-32B-FP8"
NAMES["Qwen3-30B-A3B"] = "Qwen3-30B-A3B"
NAMES["Qwen3-8B"] = "Qwen3-8B"
MODELS = ["Qwen3-32B", "Qwen3-32B-FP8", "Qwen3-30B-A3B", "Qwen3-8B", "Mistral 24B", "Qwen2.5-32B", "Qwen2.5-7B"]
SHORT = {"Qwen3-32B": "Q3-32B", "Qwen3-32B-FP8": "Q3-32B-FP8", "Qwen3-30B-A3B": "Q3-30B-A3B", "Qwen3-8B": "Q3-8B",
         "Mistral 24B": "Mistral", "Qwen2.5-32B": "Q2.5-32B", "Qwen2.5-7B": "Q2.5-7B"}
# Parameters in billions (total; the MoE model uses only 3.3B of them per token).
SIZE = {"Qwen3-32B": "32.8B", "Qwen3-32B-FP8": "32.8B (8-bit)", "Qwen3-30B-A3B": "30.5B (3.3B active)",
        "Qwen3-8B": "8.2B", "Mistral 24B": "24B", "Qwen2.5-32B": "32.5B", "Qwen2.5-7B": "7.6B"}
out = {}

# ---------------- 1. Labels of the 48 old answer sets ----------------
by_set = sa.labels_by_set(sa.load_rounds())         # answer set -> question id -> label (first 100)
first_100 = set(next(iter(by_set.values())))
key5 = json.load(open(JUDGE / "round5" / "key.json"))
q5 = key5["questions"]
for number, batch in enumerate(key5["batches"], start=1):
    given = json.load(open(JUDGE / "round5" / f"labels_{number}.json"))
    for qid in batch["new"]:
        for aid, names in q5[qid]["answers"].items():
            for name in names:
                by_set[name][qid] = given[qid][aid]
for qid, q in q5.items():
    if qid not in first_100:
        for name in q["no_answer"]:
            by_set[name][qid] = "no_answer"

# ---------------- 2. Labels of the 36 new answer sets (round 6) ----------------
key6 = json.load(open(JUDGE / "round6" / "key.json"))
q6 = key6["questions"]
labels6 = {}
for number in range(1, len(key6["batches"]) + 1):
    labels6[number] = json.load(open(JUDGE / "round6" / f"labels_{number}.json"))
for name in key6["answer_sets"]:
    by_set[name] = {}


def put(name, qid, label):
    """Give one answer its label; stop if the label is odd or the answer already has one."""
    if label not in sa.LABELS:
        raise SystemExit(f"bad label {label!r} for {name} {qid}")
    if qid in by_set[name]:
        raise SystemExit(f"{name} {qid} got two labels")
    by_set[name][qid] = label


for number, batch in enumerate(key6["batches"], start=1):
    for qid in batch["new"]:
        for aid, names in q6[qid]["answers"].items():
            for name in names:
                put(name, qid, labels6[number][qid][aid])
for qid, record in q6.items():
    for name, label in record["reused"].items():      # same text as an old answer: its label
        put(name, qid, label)
    for name in record["no_answer"]:                   # the exact "could not find" sentence
        put(name, qid, "no_answer")

# ---------------- 3. Checks: the judge, and that nothing is missing ----------------
first_batch = {}
for number, batch in enumerate(key6["batches"], start=1):
    for qid in batch["new"]:
        first_batch[qid] = number
same = total = 0
for number, batch in enumerate(key6["batches"], start=1):
    qid = batch["repeat"]
    if qid:
        for aid in q6[qid]["answers"]:
            total += 1
            same += labels6[first_batch[qid]][qid][aid] == labels6[number][qid][aid]
print("round 6 repeats: same label twice for %d of %d answers (%.1f%%)" % (same, total, 100 * same / total))
kept = Counter()
seen = Counter()
for number, batch in enumerate(key6["batches"], start=1):
    for qid in batch["new"]:
        for aid, old_label in q6[qid]["anchors"].items():
            kind = "correct" if old_label == "correct" else "other"
            seen[kind] += 1
            kept[kind] += labels6[number][qid][aid] == old_label
for kind in ["correct", "other"]:
    print("round 6 anchors that were '%s' before: %d of %d kept (%.1f%%)" % (
        kind, kept[kind], seen[kind], 100 * kept[kind] / seen[kind]))
out["judge_checks"] = {"repeats_same": [same, total], "anchors_correct_kept": [kept["correct"], seen["correct"]],
                       "anchors_other_kept": [kept["other"], seen["other"]]}

ids = sorted(q6)
if set(ids) != set(q5):
    raise SystemExit("round 5 and round 6 do not have the same questions")
for name, labels in by_set.items():
    missing = [q for q in ids if q not in labels]
    if missing:
        raise SystemExit(f"{name} has no label for {len(missing)} questions, e.g. {missing[:3]}")
print("all", len(by_set), "answer sets have a label for all", len(ids), "questions")

sets = []
for name in sorted(by_set):
    doc_type, folder, collection = name.split("/")
    sets.append({"name": name, "format": doc_type, "folder": folder, "collection": collection,
                 "model": NAMES[folder], "chunks": sa.chunk_type(collection)})
for m in MODELS:
    if len([s for s in sets if s["model"] == m]) != 12:
        raise SystemExit(f"{m} does not have 12 answer sets")
old_sets = [s for s in sets if s["model"] in ["Qwen3-32B", "Mistral 24B", "Qwen2.5-32B", "Qwen2.5-7B"]]


# ---------------- helpers ----------------
def avg(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def pick(model=None, chunks=None, doc_type=None):
    """The answer sets of one model / chunk type / format (None = any)."""
    return [s for s in sets if (model is None or s["model"] == model) and
            (chunks is None or s["chunks"] == chunks) and (doc_type is None or s["format"] == doc_type)]


def score(wanted, qids):
    """Score out of 100 of the wanted answer sets over the questions."""
    return 100 * avg(P[by_set[s["name"]][q]] for s in wanted for q in qids)


def per_question(wanted, qids):
    """Question id -> average points over the wanted answer sets."""
    return {q: avg(P[by_set[s["name"]][q]] for s in wanted) for q in qids}


def interval(values):
    """95% bootstrap interval of the mean of the values, times 100."""
    rng = random.Random(SEED)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(DRAWS))
    return 100 * means[int(0.025 * DRAWS)], 100 * means[int(0.975 * DRAWS)]


def gap(first, second, qids):
    """First minus second (points out of 100), paired by question, with its 95% interval."""
    a = per_question(first, qids)
    b = per_question(second, qids)
    diffs = [a[q] - b[q] for q in qids]
    low, high = interval(diffs)
    return 100 * avg(diffs), low, high


def show_row(label, values, width=11, fmt="%11.1f"):
    print("  %-26s" % label + "".join(fmt % v for v in values))


def header(label, names, width=11):
    print("  %-26s" % label + "".join(("%" + str(width) + "s") % n[:width] for n in names))


types_all = sorted(set(q["type"] for q in q6.values()))
big_types = [t for t in types_all if sum(1 for q in q6.values() if q["type"] == t) >= 30]
qs_of_type = {t: [q for q in ids if q6[q]["type"] == t] for t in big_types}
companies = sorted(set(q["company"] for q in q6.values()))
qs_of_company = {c: [q for q in ids if q6[q]["company"] == c] for c in companies}

# ---------------- 4. Overall score of each model ----------------
print("\n######## OVERALL (12 answer sets per model, 1,071 questions) ########")
print("  %-14s %-20s %7s %17s" % ("model", "size", "score", "95% interval"))
out["overall"] = {}
for m in MODELS:
    values = list(per_question(pick(m), ids).values())
    low, high = interval(values)
    sc = score(pick(m), ids)
    print("  %-14s %-20s %7.1f %8.1f to %5.1f" % (m, SIZE[m], sc, low, high))
    out["overall"][m] = {"score": round(sc, 1), "low": round(low, 1), "high": round(high, 1)}

# ---------------- 5. The comparisons the new models were added for ----------------
print("\n######## HEAD TO HEAD (A minus B, points out of 100, paired by question) ########")
PAIRS = [("Qwen3-32B-FP8", "Qwen3-32B", "8-bit weights vs full precision"),
         ("Qwen3-8B", "Qwen2.5-7B", "new vs old generation, small"),
         ("Qwen3-32B", "Qwen2.5-32B", "new vs old generation, large"),
         ("Qwen3-30B-A3B", "Qwen3-32B", "mixture of experts vs dense"),
         ("Qwen3-8B", "Qwen3-32B", "8B vs 32B, same family"),
         ("Qwen3-8B", "Qwen3-30B-A3B", "dense 8B vs MoE"),
         ("Qwen3-30B-A3B", "Mistral 24B", "MoE vs Mistral"),
         ("Qwen3-8B", "Mistral 24B", "8B vs Mistral 24B"),
         ("Qwen3-8B", "Qwen2.5-32B", "8B vs older 32B")]
out["head_to_head"] = []
print("  %-30s %-32s %-22s %s" % ("A vs B", "what it tests", "all chunk types", "plain / with path / enriched"))
for a, b, what in PAIRS:
    g, low, high = gap(pick(a), pick(b), ids)
    by_chunks = []
    for c in sa.CHUNK_TYPES:
        gc, lc, hc = gap(pick(a, c), pick(b, c), ids)
        by_chunks.append((gc, lc, hc))
    print("  %-30s %-32s %+5.1f (%+.1f to %+.1f)  " % (a + " vs " + b, what, g, low, high) +
          "  ".join("%+5.1f (%+.1f..%+.1f)" % x for x in by_chunks))
    out["head_to_head"].append({"a": a, "b": b, "what": what, "gap": round(g, 1), "low": round(low, 1),
                                "high": round(high, 1),
                                "by_chunks": {c: [round(v, 1) for v in x] for c, x in zip(sa.CHUNK_TYPES, by_chunks)}})

# ---------------- 6. Model x chunk type, model x format ----------------
print("\n######## MODEL x CHUNK TYPE (4 formats averaged) ########")
header("model", sa.CHUNK_TYPES + ["path - plain", "enr - path", "all"], 13)
out["model_x_chunks"] = {}
for m in MODELS:
    row = [score(pick(m, c), ids) for c in sa.CHUNK_TYPES]
    show_row(m, row + [row[1] - row[0], row[2] - row[1], score(pick(m), ids)], fmt="%13.1f")
    out["model_x_chunks"][m] = {c: round(v, 1) for c, v in zip(sa.CHUNK_TYPES, row)}
row = [score(pick(None, c), ids) for c in sa.CHUNK_TYPES]
show_row("all 7 models", row + [row[1] - row[0], row[2] - row[1], score(sets, ids)], fmt="%13.1f")

print("\n######## MODEL x FORMAT (3 chunk types averaged) ########")
header("model", sa.DOC_TYPES + ["max - min"], 13)
out["model_x_format"] = {}
for m in MODELS:
    row = [score(pick(m, None, f), ids) for f in sa.DOC_TYPES]
    show_row(m, row + [max(row) - min(row)], fmt="%13.1f")
    out["model_x_format"][m] = {f: round(v, 1) for f, v in zip(sa.DOC_TYPES, row)}
row = [score(pick(None, None, f), ids) for f in sa.DOC_TYPES]
show_row("all 7 models", row + [max(row) - min(row)], fmt="%13.1f")

# What moves the score most: the model, the chunk type or the format?
model_scores = [score(pick(m), ids) for m in MODELS]
chunk_scores = [score(pick(None, c), ids) for c in sa.CHUNK_TYPES]
format_scores = [score(pick(None, None, f), ids) for f in sa.DOC_TYPES]
print("\nspread of the averages (best minus worst): model %.1f, chunk type %.1f, format %.1f" % (
    max(model_scores) - min(model_scores), max(chunk_scores) - min(chunk_scores), max(format_scores) - min(format_scores)))
out["spreads"] = {"model": round(max(model_scores) - min(model_scores), 1),
                  "chunk_type": round(max(chunk_scores) - min(chunk_scores), 1),
                  "format": round(max(format_scores) - min(format_scores), 1)}


# ---------------- 7. Winners by category ----------------
def compare(label, chunks=None, doc_type=None, qids=None):
    """Score every model in one category, and the gap between the top two."""
    qids = ids if qids is None else qids
    scores = {m: score(pick(m, chunks, doc_type), qids) for m in MODELS}
    ranked = sorted(MODELS, key=lambda m: -scores[m])
    g, low, high = gap(pick(ranked[0], chunks, doc_type), pick(ranked[1], chunks, doc_type), qids)
    return {"category": label, "n": len(qids), "scores": {m: round(scores[m], 1) for m in MODELS},
            "winner": ranked[0], "runner_up": ranked[1], "gap": round(g, 1), "low": round(low, 1),
            "high": round(high, 1), "clear": low > 0}


groups = {"overall": [compare("all")],
          "by chunk type": [compare(c, chunks=c) for c in sa.CHUNK_TYPES],
          "by format": [compare(f, doc_type=f) for f in sa.DOC_TYPES],
          "by question type": [compare(t, qids=qs_of_type[t]) for t in big_types],
          "by company": [compare(c, qids=qs_of_company[c]) for c in companies]}
print("\n######## WINNERS BY CATEGORY (7 models) ########")
for group, rows in groups.items():
    print("\n" + group)
    print("  %-20s %5s" % ("category", "n") + "".join("%11s" % SHORT[m] for m in MODELS) + "   winner, gap to 2nd (95%)")
    for r in rows:
        print("  %-20s %5d" % (r["category"][:20], r["n"]) + "".join("%11.1f" % r["scores"][m] for m in MODELS) +
              "   %s %+.1f (%+.1f to %+.1f) %s" % (SHORT[r["winner"]], r["gap"], r["low"], r["high"],
                                                   "clear" if r["clear"] else "too close"))
out["winners"] = groups

print("\ncells (format, chunk type): score of each model, * = top of the cell")
print("  %-12s %-10s" % ("format", "chunks") + "".join("%11s" % SHORT[m] for m in MODELS))
cell_wins = Counter()
out["cells"] = []
for f in sa.DOC_TYPES:
    for c in sa.CHUNK_TYPES:
        cell = {m: score(pick(m, c, f), ids) for m in MODELS}
        top = max(cell.values())
        for m in MODELS:
            if cell[m] == top:
                cell_wins[m] += 1
        print("  %-12s %-10s" % (f, c) + "".join(("%10.1f%s" % (cell[m], "*" if cell[m] == top else " ")) for m in MODELS))
        out["cells"].append({"format": f, "chunks": c, **{m: round(cell[m], 1) for m in MODELS}})
print("top of a cell (ties count for each):", dict(cell_wins))
out["cell_wins"] = dict(cell_wins)

# ---------------- 8. Label shares, and what happens on plain chunks ----------------
print("\n######## LABEL SHARES (%% of answers) ########")
print("  %-14s %-10s %9s %9s %9s %10s" % ("model", "chunks", "correct", "partly", "wrong", "no answer"))
out["label_shares"] = {}
for m in MODELS:
    out["label_shares"][m] = {}
    for c in [None] + sa.CHUNK_TYPES:
        counts = Counter(by_set[s["name"]][q] for s in pick(m, c) for q in ids)
        n = sum(counts.values())
        shares = {l: 100 * counts[l] / n for l in sa.LABELS}
        print("  %-14s %-10s %8.1f%% %8.1f%% %8.1f%% %9.1f%%" % (m if c is None else "", c or "all",
              shares["correct"], shares["partly"], shares["wrong"], shares["no_answer"]))
        out["label_shares"][m][c or "all"] = {l: round(v, 1) for l, v in shares.items()}

# ---------------- 9. Accuracy when the model answers ----------------
print("\n######## WHEN THE MODEL ANSWERS ########")
# 'Answerable' = at least half of the 48 OLD answer sets got it fully right (same as extra_analysis.py).
answerable = [q for q in ids if sum(1 for s in old_sets if by_set[s["name"]][q] == "correct") >= 24]
print("answerable questions (24+ of the 48 old sets fully right):", len(answerable))
print("  %-14s %10s %18s %20s %26s" % ("model", "answers", "score if answered", "wrong share if ans.", "'no answer' on answerable"))
out["answered_only"] = {}
for m in MODELS:
    labs = [by_set[s["name"]][q] for s in pick(m) for q in ids]
    answered = [l for l in labs if l != "no_answer"]
    rate = 100 * len(answered) / len(labs)
    when = 100 * avg(P[l] for l in answered)
    wrong = 100 * sum(1 for l in answered if l == "wrong") / len(answered)
    on_answerable = [by_set[s["name"]][q] for s in pick(m) for q in answerable]
    missed = 100 * sum(1 for l in on_answerable if l == "no_answer") / len(on_answerable)
    print("  %-14s %9.1f%% %17.1f %19.1f%% %25.1f%%" % (m, rate, when, wrong, missed))
    out["answered_only"][m] = {"answer_rate": round(rate, 1), "score_when_answered": round(when, 1),
                               "wrong_share_when_answered": round(wrong, 1),
                               "no_answer_on_answerable": round(missed, 1)}

# ---------------- 10. Hedged answers and cut-off answers (needs the answer texts) ----------------
print("\n######## HEDGES AND CUT-OFFS ########")
answers, cut_off = mb.load_answers([s["name"] for s in sets], ids)
NOT_FOUND_WORDS = re.compile(r"could not find|couldn't find|not (?:found|mentioned|provided|specified|available|"
                             r"included) in|do(?:es)? not (?:contain|include|mention|provide|specify)|"
                             r"no (?:information|mention)", re.I)


def kind_of(text):
    """'refusal' = only the not-found sentence, 'hedged' = an answer that also says something is not found,
    'answer' = no not-found words at all."""
    t = mb.without_sources(text)
    if t == mb.NO_ANSWER or t == "":
        return "refusal"
    if NOT_FOUND_WORDS.search(t):
        return "hedged"
    return "answer"


print("  %-14s %9s %9s %9s   %-44s %12s" % ("model", "refusal", "hedged", "answer", "labels of the hedged answers",
                                           "score hedged"))
out["hedges"] = {}
for m in MODELS:
    kinds = Counter()
    hedged_labels = Counter()
    for s in pick(m):
        for q in ids:
            k = kind_of(answers[s["name"]][q])
            kinds[k] += 1
            if k == "hedged":
                hedged_labels[by_set[s["name"]][q]] += 1
    n = sum(kinds.values())
    nh = sum(hedged_labels.values())
    shares = ", ".join("%s %.0f%%" % (l, 100 * hedged_labels[l] / nh) for l in sa.LABELS)
    sc = 100 * sum(P[l] * c for l, c in hedged_labels.items()) / nh
    print("  %-14s %8.1f%% %8.1f%% %8.1f%%   %-44s %12.1f" % (m, 100 * kinds["refusal"] / n, 100 * kinds["hedged"] / n,
                                                           100 * kinds["answer"] / n, shares, sc))
    out["hedges"][m] = {"refusal": round(100 * kinds["refusal"] / n, 1), "hedged": round(100 * kinds["hedged"] / n, 1),
                        "hedged_labels": dict(hedged_labels), "hedged_score": round(sc, 1)}

print("\n  %-14s %8s %s" % ("model", "cut off", "labels of the cut-off answers (600-token cap)"))
out["cut_off"] = {}
for m in MODELS:
    labs = Counter(by_set[s["name"]][q] for s in pick(m) for q in ids if cut_off[s["name"]][q])
    print("  %-14s %8d %s" % (m, sum(labs.values()), dict(labs)))
    out["cut_off"][m] = dict(labs)

# ---------------- 11. Speed against score ----------------
print("\n######## SPEED (run logs, one run per answer set) ########")
logs = {}
for path in ANSWERS.glob("*/*/run_log.jsonl"):
    for line in open(path):
        r = json.loads(line)
        logs[(path.parts[-3], path.parts[-2], r["collection"])] = r     # the latest run of each wins
print("  %-14s %5s %13s %13s %11s %11s %7s %18s" % ("model", "runs", "gen s / 1071", "load s (med)", "prompt tok/q",
                                                      "new tok/q", "score", "points per gen-min"))
out["speed"] = {}
for m in MODELS:
    runs = [logs[(s["format"], s["folder"], s["collection"])] for s in pick(m)
            if (s["format"], s["folder"], s["collection"]) in logs]
    gen = avg(r["generate_seconds"] for r in runs)
    loads = sorted(r["load_seconds"] for r in runs)
    load = loads[len(loads) // 2]
    pt = avg(r["prompt_tokens"] / r["questions"] for r in runs)
    nt = avg(r["new_tokens"] / r["questions"] for r in runs)
    sc = score(pick(m), ids)
    vllm = sorted(set(r.get("vllm", "?") for r in runs))
    print("  %-14s %5d %13.0f %13.0f %11.0f %11.0f %7.1f %18.1f   vllm %s" % (m, len(runs), gen, load, pt, nt, sc,
                                                                            60 * sc / gen, ",".join(vllm)))
    out["speed"][m] = {"runs": len(runs), "gen_seconds": round(gen, 1), "load_seconds_median": round(load, 1),
                       "prompt_tok_q": round(pt), "new_tok_q": round(nt), "score": round(sc, 1), "vllm": vllm}

# ---------------- 12. Pairwise win rates (same format and chunk type, every question) ----------------
print("\n######## PAIRWISE (same cell, same question) ########")
print("  %-32s %8s %8s %8s %20s" % ("A vs B", "A wins", "tie", "B wins", "A wins of non-ties"))


def one_set(m, f, c):
    return pick(m, c, f)[0]["name"]


out["pairwise"] = {}
for i, a in enumerate(MODELS):
    for b in MODELS[i + 1:]:
        w = t = l = 0
        for f in sa.DOC_TYPES:
            for c in sa.CHUNK_TYPES:
                la, lb = by_set[one_set(a, f, c)], by_set[one_set(b, f, c)]
                for q in ids:
                    x, y = P[la[q]], P[lb[q]]
                    if x > y:
                        w += 1
                    elif x < y:
                        l += 1
                    else:
                        t += 1
        n = w + t + l
        print("  %-32s %7.1f%% %7.1f%% %7.1f%% %19.1f%%" % (a + " vs " + b, 100 * w / n, 100 * t / n, 100 * l / n,
                                                          100 * w / (w + l) if w + l else float("nan")))
        out["pairwise"][a + " vs " + b] = {"a_wins": round(100 * w / n, 1), "tie": round(100 * t / n, 1),
                                          "b_wins": round(100 * l / n, 1)}

# ---------------- 13. FP8 against full precision, answer by answer ----------------
print("\n######## Qwen3-32B-FP8 vs Qwen3-32B, answer by answer ########")
identical = same_label = n = 0
for f in sa.DOC_TYPES:
    for c in sa.CHUNK_TYPES:
        a, b = one_set("Qwen3-32B-FP8", f, c), one_set("Qwen3-32B", f, c)
        for q in ids:
            n += 1
            ta = mb.same_text(mb.without_sources(answers[a][q]))
            tb = mb.same_text(mb.without_sources(answers[b][q]))
            identical += ta == tb
            same_label += by_set[a][q] == by_set[b][q]
print("word-for-word the same answer: %d of %d (%.1f%%); same label: %d (%.1f%%)" % (
    identical, n, 100 * identical / n, same_label, 100 * same_label / n))
out["fp8_vs_bf16"] = {"identical_text": [identical, n], "same_label": [same_label, n]}

# ---------------- 14. Hard questions ----------------
print("\n######## HARD QUESTIONS ########")
hard = [q for q in ids if avg(P[by_set[s["name"]][q]] for s in old_sets) < 0.2]
print("questions the 48 old sets average under 0.2 on:", len(hard))
print("score of each model on them:", {m: round(score(pick(m), hard), 1) for m in MODELS})
gets = {m: set(q for q in ids if avg(P[by_set[s["name"]][q]] for s in pick(m)) >= 0.5) for m in MODELS}
print("questions a model gets right (its 12 sets average 0.5 or more):", {m: len(gets[m]) for m in MODELS})
nobody = [q for q in ids if all(q not in gets[m] for m in MODELS)]
print("questions none of the 7 models gets right:", len(nobody))
only = {m: len([q for q in gets[m] if all(q not in gets[o] for o in MODELS if o != m)]) for m in MODELS}
print("questions only this model gets right:", only)
out["hard"] = {"hard_by_old_sets": len(hard), "score_on_hard": {m: round(score(pick(m), hard), 1) for m in MODELS},
               "model_gets": {m: len(gets[m]) for m in MODELS}, "nobody_gets": len(nobody), "only_this_model": only}

# ---------------- 15. Retrieval against answering (first 100 questions) ----------------
print("\n######## WHEN THE RIGHT CHUNK WAS NOT RETRIEVED (first 100 questions) ########")
relevant = sa.chunk_labels()
q100 = sorted(first_100)
found = {s["name"]: sa.right_chunk_found(s["name"], set(q100), relevant) for s in sets}
print("  %-14s %-10s %6s %10s %6s %10s   %s" % ("model", "chunks", "yes n", "score|yes", "no n", "score|no",
                                              "labels when the right chunk was missing"))
out["retrieval"] = []
for m in MODELS:
    for c in sa.CHUNK_TYPES:
        yes = [P[by_set[s["name"]][q]] for s in pick(m, c) for q in q100 if found[s["name"]][q] == "yes"]
        no_labels = Counter(by_set[s["name"]][q] for s in pick(m, c) for q in q100 if found[s["name"]][q] == "no")
        nn = sum(no_labels.values())
        score_no = 100 * sum(P[l] * k for l, k in no_labels.items()) / nn if nn else float("nan")
        shares = ", ".join("%s %.0f%%" % (l, 100 * no_labels[l] / nn) for l in sa.LABELS) if nn else "-"
        print("  %-14s %-10s %6d %10.1f %6d %10.1f   %s" % (m, c, len(yes), 100 * avg(yes), nn, score_no, shares))
        out["retrieval"].append({"model": m, "chunks": c, "yes_n": len(yes), "score_yes": round(100 * avg(yes), 1),
                                 "no_n": nn, "no_labels": dict(no_labels)})

# ---------------- 16. Best and worst answer sets ----------------
print("\n######## THE 84 ANSWER SETS: top 10 and bottom 5 ########")
ranked = sorted(sets, key=lambda s: -score([s], ids))
for s in ranked[:10] + ranked[-5:]:
    print("  %5.1f  %-14s %-12s %s" % (score([s], ids), s["model"], s["format"], s["chunks"]))
out["answer_sets"] = [{"score": round(score([s], ids), 1), "model": s["model"], "format": s["format"],
                       "chunks": s["chunks"], "name": s["name"]} for s in ranked]

open(OUT, "w").write(json.dumps(out, indent=1))
print("\nwrote", OUT)
