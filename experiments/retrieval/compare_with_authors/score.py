"""Score our 4 systems and the authors' 2 runs with the same judge, on the same 100 questions.

Run it from the project folder, after both rounds are judged:
    python3 experiments/retrieval/compare_with_authors/score.py

It prints three checks on the judge, the table and the differences, and writes scores.json.
A chunk that is a copy of one higher in the same top 5 (same document, same text) counts as
not relevant, so the same chunk cannot count as two hits.
"""

import json
import random
from pathlib import Path

from make_judge_batches import load_json, read_labels
from metrics import scores

HERE = Path(__file__).resolve().parent
K = 5
MEASURES = ["recall", "precision", "mrr", "ndcg"]
BOOTSTRAP_ROUNDS = 4000
BOOTSTRAP_SEED = 7

# The pairs we compare: (system, minus this system).
PAIRS = [
    ("ours, with path", "ours, plain"),
    ("ours, enriched (reranked)", "ours, with path"),
    ("ours, with path", "authors, normal chunks"),
    ("ours, enriched (reranked)", "authors, normal chunks"),
    ("ours, with path", "authors, fewer-token chunks"),
    ("ours, enriched (reranked)", "authors, fewer-token chunks"),
]


def same_answer_twice(every_copy):
    """How many chunks of the questions judged twice got the same label both times."""
    same = 0
    total = 0
    for copies in every_copy.values():
        if len(copies) == 2:
            for chunk, label in copies[0].items():
                total += 1
                if copies[1][chunk] == label:
                    same += 1
    return same, total


def relevance_lists(key, labels):
    """System -> question id -> (True or False for each chunk of the top 5, number of expected passages)."""
    lists = {}
    for qid, q in key["questions"].items():
        for system, ids in q["top5"].items():
            relevant = []
            for chunk, is_copy in zip(ids, q["copy_of_higher"][system]):
                relevant.append(labels[qid][chunk] and not is_copy)
            lists.setdefault(system, {})[qid] = (relevant, q["expected_passages"])
    return lists


def average(per_question):
    """The mean of each measure over the questions, and how many questions got a useful chunk."""
    totals = {}
    for measure in MEASURES:
        totals[measure] = 0.0
    useful = 0
    for relevant, expected in per_question.values():
        result = scores(relevant, expected, K)
        for measure in MEASURES:
            totals[measure] += result[measure]
        if True in relevant[:K]:
            useful += 1
    means = {}
    for measure in MEASURES:
        means[measure] = round(totals[measure] / len(per_question), 3)
    means["useful"] = useful
    return means


def differences(first, second):
    """For each measure: the mean of (first - second) over the questions, and a 95% interval.
    The interval comes from the bootstrap: draw 100 questions at random (repeats allowed)
    4,000 times, and see where the middle 95% of the means fall. If the interval does not
    hold 0, the difference is real and not luck of the sample."""
    rng = random.Random(BOOTSTRAP_SEED)
    out = {}
    for measure in MEASURES:
        gaps = []
        for qid in sorted(first):
            relevant_1, expected_1 = first[qid]
            relevant_2, expected_2 = second[qid]
            gaps.append(scores(relevant_1, expected_1, K)[measure] - scores(relevant_2, expected_2, K)[measure])
        means = []
        for _ in range(BOOTSTRAP_ROUNDS):
            total = 0.0
            for _ in gaps:
                total += rng.choice(gaps)
            means.append(total / len(gaps))
        means.sort()
        low = means[int(0.025 * BOOTSTRAP_ROUNDS)]
        high = means[int(0.975 * BOOTSTRAP_ROUNDS)]
        out[measure] = {"mean": round(sum(gaps) / len(gaps), 3), "low": round(low, 3), "high": round(high, 3)}
    return out


def main():
    key1 = load_json(HERE / "round1" / "key.json")
    key2 = load_json(HERE / "round2" / "key.json")
    labels1, copies1 = read_labels(HERE / "round1", key1)
    labels2, copies2 = read_labels(HERE / "round2", key2)
    checks = {}

    # Check 1: the judge gives the same answer twice.
    print("Checks on the judge")
    for name, copies in (("round 1", copies1), ("round 2", copies2)):
        same, total = same_answer_twice(copies)
        checks[name + ", same label twice"] = f"{same} of {total}"
        print(f"  {name}: {same} of {total} chunks judged twice got the same label both times")

    # Check 2: the anchors (our chunks judged again in round 2) keep their round-1 label.
    kept = {True: 0, False: 0}
    count = {True: 0, False: 0}
    for qid, q in key2["questions"].items():
        for id_round_2, id_round_1 in q["anchors"].items():
            before = labels1[qid][id_round_1]
            count[before] += 1
            if labels2[qid][id_round_2] == before:
                kept[before] += 1
    checks["anchors called relevant in round 1, same in round 2"] = f"{kept[True]} of {count[True]}"
    checks["anchors called not relevant in round 1, same in round 2"] = f"{kept[False]} of {count[False]}"
    print(f"  anchors: {kept[True]} of {count[True]} called relevant in round 1, and "
          f"{kept[False]} of {count[False]} called not relevant, got the same label in round 2")

    # Check 3: our judge next to the authors' judge (GPT-4.1), on the authors' chunks.
    pairs = {}                    # one entry per chunk of a question: (GPT-4.1 label, our label)
    copies = {}
    for qid, q in key2["questions"].items():
        for run, ids in q["top5"].items():
            copies[run] = copies.get(run, 0) + q["copy_of_higher"][run].count(True)
            for chunk, gpt41 in zip(ids, q["gpt41_relevant"][run]):
                pairs[qid + " " + chunk] = (gpt41, labels2[qid][chunk])
    gpt41_yes = 0
    ours_yes = 0
    for gpt41, ours in pairs.values():
        gpt41_yes += gpt41
        ours_yes += ours
    checks["authors' chunks judged"] = len(pairs)
    checks["relevant by GPT-4.1"] = gpt41_yes
    checks["relevant by our judge"] = ours_yes
    print(f"  the authors' {len(pairs)} chunks: GPT-4.1 called {gpt41_yes} relevant "
          f"({100 * gpt41_yes / len(pairs):.0f}%), our judge {ours_yes} ({100 * ours_yes / len(pairs):.0f}%)")
    for run, n in copies.items():
        checks[run + ", copies in the top 5"] = n
        print(f"  {run}: {n} of the 500 top-5 results copy a chunk higher in the same list")

    # The table.
    lists = relevance_lists(key1, labels1)
    lists.update(relevance_lists(key2, labels2))
    table = {}
    print(f"\n{'system (top 5, same judge)':34} {'useful':>7} {'recall':>7} {'precision':>9} {'MRR':>6} {'NDCG':>6}")
    for system in ["authors, normal chunks", "authors, fewer-token chunks", "ours, plain", "ours, with path",
                   "ours, enriched (reranked)", "ours, enriched + company filter"]:
        means = average(lists[system])
        table[system] = means
        print(f"{system:34} {means['useful']:>3}/100 {means['recall']:7.3f} {means['precision']:9.3f} "
              f"{means['mrr']:6.3f} {means['ndcg']:6.3f}")

    # The differences, with their 95% intervals.
    gaps = {}
    print("\nDifferences (mean, and 95% interval)")
    for first, second in PAIRS:
        result = differences(lists[first], lists[second])
        gaps[first + "  minus  " + second] = result
        print(f"  {first}  minus  {second}")
        parts = []
        for measure in MEASURES:
            r = result[measure]
            parts.append(f"{measure} {r['mean']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]")
        print("     " + "   ".join(parts))

    out = {"k": K, "questions": len(key1["questions"]), "checks": checks, "table": table, "differences": gaps}
    (HERE / "scores.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("\nwrote", HERE / "scores.json")


if __name__ == "__main__":
    main()
