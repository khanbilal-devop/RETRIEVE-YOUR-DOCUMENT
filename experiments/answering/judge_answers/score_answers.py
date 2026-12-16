"""Score the answer sets with the judge's labels, on the 100 questions of the retrieval check.

Run it from the project folder, after the batches are judged:
    python3 experiments/answering/judge_answers/score_answers.py

Each answer has one label: correct, partly, wrong or no_answer (no_answer is either the judge's
label, or our "could not find" sentence that make_answer_batches.py marked without the judge).
From round 2 on, an answer with the same text as one judged in an earlier round keeps that label.
The score of an answer set is the number of correct answers plus half the partly ones, out of 100.

It prints the checks on the judge, the table, the differences with their 95% intervals, and, for
the md answers, the labels split by whether the right chunk was in the top 5. It writes scores.json.
"""

import json
import random
from pathlib import Path

from make_answer_batches import load_json, read_labels

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                   # the project folder
OUT_FILE = HERE / "scores.json"
ANSWERS = ROOT / "output" / "answers"
RETRIEVAL_ROUND_1 = ROOT / "experiments" / "retrieval" / "compare_with_authors" / "round1"
ROUNDS = [1, 2, 3, 4]               # a round without a key.json yet is skipped

LABELS = ["correct", "partly", "wrong", "no_answer"]
POINTS = {"correct": 1.0, "partly": 0.5, "wrong": 0.0, "no_answer": 0.0}
BOOTSTRAP_ROUNDS = 4000
BOOTSTRAP_SEED = 7

# Short names for the table, in the order the table lists them.
MODEL_NAMES = {
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral 24B",
    "Qwen2.5-32B-Instruct": "Qwen2.5-32B",
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
    "Qwen3-32B": "Qwen3-32B",
}
DOC_TYPES = ["md", "docx", "pdf_pymupdf", "pdf_docling"]
CHUNK_TYPES = ["plain", "with path", "enriched"]

# The pairs we compare: (answer set, minus this answer set). A pair with a set we do not have yet is skipped.
PAIRS = []
# md: first the chunk text, then the model.
for model in ["Mistral 24B", "Qwen2.5-32B", "Qwen2.5-7B"]:
    PAIRS.append((f"md, {model}, with path", f"md, {model}, plain"))
for model in ["Mistral 24B", "Qwen2.5-32B", "Qwen2.5-7B"]:
    PAIRS.append((f"md, {model}, enriched", f"md, {model}, with path"))
PAIRS.append(("md, Qwen3-32B, enriched", "md, Qwen2.5-32B, enriched"))
PAIRS.append(("md, Qwen2.5-32B, enriched", "md, Qwen2.5-7B, enriched"))
PAIRS.append(("md, Mistral 24B, enriched", "md, Qwen2.5-32B, enriched"))
# DOCX and PDF, for each model: each one next to md (with path, then enriched), the two PDF
# parsers, and in each one the path over plain and enriched over the path.
for model in ["Mistral 24B", "Qwen2.5-32B", "Qwen2.5-7B"]:
    for chunks in ["with path", "enriched"]:
        for doc_type in ["docx", "pdf_pymupdf", "pdf_docling"]:
            PAIRS.append((f"{doc_type}, {model}, {chunks}", f"md, {model}, {chunks}"))
        PAIRS.append((f"pdf_docling, {model}, {chunks}", f"pdf_pymupdf, {model}, {chunks}"))
    for doc_type in ["docx", "pdf_pymupdf", "pdf_docling"]:
        PAIRS.append((f"{doc_type}, {model}, with path", f"{doc_type}, {model}, plain"))
        PAIRS.append((f"{doc_type}, {model}, enriched", f"{doc_type}, {model}, with path"))


def chunk_type(collection):
    """'chunks_with_path_docx_filtered' -> 'with path'."""
    if collection.startswith("plain_chunks"):
        return "plain"
    if collection.startswith("chunks_with_path"):
        return "with path"
    return "enriched"


def short_name(answer_set):
    """'md/Qwen2.5-32B-Instruct/chunks_with_path_filtered' -> 'md, Qwen2.5-32B, with path'."""
    doc_type, model, collection = answer_set.split("/")
    return doc_type + ", " + MODEL_NAMES.get(model, model) + ", " + chunk_type(collection)


def table_order(answer_set):
    """Where an answer set goes in the table: by document type, then model, then chunks."""
    doc_type, model, collection = answer_set.split("/")
    return (DOC_TYPES.index(doc_type), list(MODEL_NAMES).index(model), CHUNK_TYPES.index(chunk_type(collection)))


def load_rounds():
    """Round number -> (key, labels, every set of labels a question got), for each judged round."""
    rounds = {}
    for number in ROUNDS:
        folder = HERE / f"round{number}"
        if not (folder / "key.json").exists():
            continue
        key = load_json(folder / "key.json")
        labels, every_copy = read_labels(folder, key)
        rounds[number] = (key, labels, every_copy)
    return rounds


def same_label_twice(every_copy):
    """How many answers of the questions judged twice got the same label both times."""
    same = 0
    total = 0
    for copies in every_copy.values():
        if len(copies) == 2:
            for aid, label in copies[0].items():
                total += 1
                if copies[1][aid] == label:
                    same += 1
    return same, total


def anchors_kept(rounds, number):
    """How many anchors (answers of round 1 judged again in this round) got their round-1 label,
    counted apart for the anchors called correct in round 1 and the others."""
    labels_1 = rounds[1][1]
    key, labels, _ = rounds[number]
    kept = {"correct": 0, "other": 0}
    total = {"correct": 0, "other": 0}
    for qid, q in key["questions"].items():
        for aid, aid_1 in q.get("anchors", {}).items():
            before = labels_1[qid][aid_1]
            kind = "other"
            if before == "correct":
                kind = "correct"
            total[kind] += 1
            if labels[qid][aid] == before:
                kept[kind] += 1
    return kept, total


def labels_by_set(rounds):
    """Answer set -> question id -> label, over all rounds."""
    by_set = {}
    for number in rounds:
        key, labels, _ = rounds[number]
        for name in key["answer_sets"]:
            by_set[name] = {}
        for qid, q in key["questions"].items():
            for name in q["no_answer"]:
                by_set[name][qid] = "no_answer"
            for aid, names in q["answers"].items():
                for name in names:
                    by_set[name][qid] = labels[qid][aid]
            # From round 2 on: the same text as an answer judged in an earlier round keeps that label.
            for entry in q.get("same_as_earlier", []):
                earlier_labels = rounds[entry["round"]][1]
                for name in entry["sets"]:
                    by_set[name][qid] = earlier_labels[qid][entry["aid"]]
    return by_set


def count(labels_of_set, question_ids):
    """How many of the questions got each label, and the score (correct + half of partly)."""
    counts = {}
    for label in LABELS:
        counts[label] = 0
    for qid in question_ids:
        counts[labels_of_set[qid]] += 1
    counts["score"] = counts["correct"] + 0.5 * counts["partly"]
    return counts


def differences(first, second):
    """The mean of (first - second) over the questions, as points out of 100, and a 95% interval.
    The interval comes from the bootstrap: draw 100 questions at random (repeats allowed)
    4,000 times, and see where the middle 95% of the means fall. If the interval does not
    hold 0, the difference is real and not luck of the sample."""
    rng = random.Random(BOOTSTRAP_SEED)
    gaps = []
    for qid in sorted(first):
        gaps.append(100 * (POINTS[first[qid]] - POINTS[second[qid]]))
    means = []
    for _ in range(BOOTSTRAP_ROUNDS):
        total = 0.0
        for _ in gaps:
            total += rng.choice(gaps)
        means.append(total / len(gaps))
    means.sort()
    low = means[int(0.025 * BOOTSTRAP_ROUNDS)]
    high = means[int(0.975 * BOOTSTRAP_ROUNDS)]
    return {"mean": round(sum(gaps) / len(gaps), 1), "low": round(low, 1), "high": round(high, 1)}


def chunk_labels():
    """The retrieval judge's labels: question id -> our chunk id -> relevant (True) or not."""
    key = load_json(RETRIEVAL_ROUND_1 / "key.json")
    labels = {}
    for b, question_ids in enumerate(key["batches"], start=1):
        batch = load_json(RETRIEVAL_ROUND_1 / f"labels_{b}.json")
        for qid in question_ids:
            if qid in labels:                                # judged twice: keep the first batch
                continue
            labels[qid] = {}
            for cid, what in key["questions"][qid]["chunks"].items():
                if what.startswith("ours: "):
                    labels[qid][what[len("ours: "):]] = batch[qid][cid]
    return labels


def right_chunk_found(answer_set, question_ids, relevant):
    """Question id -> 'yes' if the top 5 of this answer set held a chunk the retrieval judge called
    relevant, 'no' if all 5 were judged not relevant, 'unknown' if some were never judged."""
    found = {}
    for a in load_json(ANSWERS / (answer_set + "_answers.json"))["answers"]:
        if a["id"] not in question_ids:
            continue
        known = []
        for chunk_id in a["retrieved_chunk_ids"]:
            known.append(relevant[a["id"]].get(chunk_id))
        if True in known:
            found[a["id"]] = "yes"
        elif None in known:
            found[a["id"]] = "unknown"
        else:
            found[a["id"]] = "no"
    return found


def main():
    rounds = load_rounds()
    by_set = labels_by_set(rounds)
    question_ids = sorted(rounds[1][0]["questions"])
    every_set = []
    for number in rounds:
        every_set.extend(rounds[number][0]["answer_sets"])
    names = {}                                               # short name -> answer set, in table order
    for answer_set in sorted(every_set, key=table_order):
        names[short_name(answer_set)] = answer_set

    # Checks on the judge.
    checks = {}
    print("Checks on the judge")
    for number in rounds:
        key, labels, every_copy = rounds[number]
        same, total = same_label_twice(every_copy)
        other_wordings = 0
        for qid, q in key["questions"].items():
            for aid in q["answers"]:
                if labels[qid][aid] == "no_answer":
                    other_wordings += 1
        checks[f"round {number}, same label twice"] = f"{same} of {total}"
        checks[f"round {number}, answers in other wordings called no_answer"] = other_wordings
        print(f"  round {number}: {same} of {total} answers judged twice got the same label both times;"
              f" {other_wordings} answers in other wordings were called no_answer")
        if number > 1:
            kept, total = anchors_kept(rounds, number)
            checks[f"round {number}, anchors called correct in round 1, same again"] = f"{kept['correct']} of {total['correct']}"
            checks[f"round {number}, anchors called something else in round 1, same again"] = f"{kept['other']} of {total['other']}"
            print(f"  round {number}: anchors: {kept['correct']} of {total['correct']} called correct in round 1, and "
                  f"{kept['other']} of {total['other']} called something else, got the same label again")

    # The table.
    table = {}
    print(f"\n{'answer set (100 questions)':36} {'correct':>8} {'partly':>7} {'wrong':>6} {'no answer':>10} {'score':>6}")
    for name, answer_set in names.items():
        c = count(by_set[answer_set], question_ids)
        table[name] = c
        print(f"{name:36} {c['correct']:8} {c['partly']:7} {c['wrong']:6} {c['no_answer']:10} {c['score']:6.1f}")

    # The differences, with their 95% intervals.
    gaps = {}
    print("\nDifferences in score (points out of 100; mean and 95% interval)")
    for first, second in PAIRS:
        if first not in names or second not in names:
            continue
        r = differences(by_set[names[first]], by_set[names[second]])
        gaps[first + "  minus  " + second] = r
        print(f"  {first:34} minus {second:34} {r['mean']:+6.1f}  [{r['low']:+6.1f}, {r['high']:+6.1f}]")

    # The md labels split by whether the right chunk was in the top 5
    # (the chunk labels of the retrieval check are for the md chunks only).
    relevant = chunk_labels()
    split = {}
    print("\nRight chunk in the top 5 (md)?   yes: correct / partly / wrong / no answer      no: the same      unknown")
    for name, answer_set in names.items():
        if not answer_set.startswith("md/"):
            continue
        found = right_chunk_found(answer_set, question_ids, relevant)
        split[name] = {}
        line = f"{name:32}"
        for group in ["yes", "no"]:
            ids = [qid for qid in question_ids if found[qid] == group]
            c = count(by_set[answer_set], ids)
            split[name][group] = {"questions": len(ids), **c}
            line += f"  {len(ids):3}: {c['correct']:3} / {c['partly']:2} / {c['wrong']:2} / {c['no_answer']:2}   "
        unknown = sum(1 for qid in question_ids if found[qid] == "unknown")
        split[name]["unknown"] = unknown
        print(line + f"  {unknown}")

    out = {"questions": len(question_ids), "rounds": list(rounds),
           "score": "correct + half of partly, out of 100", "checks": checks,
           "table": table, "differences": gaps, "by_right_chunk_in_top5": split}
    OUT_FILE.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("\nwrote", OUT_FILE)


if __name__ == "__main__":
    main()
