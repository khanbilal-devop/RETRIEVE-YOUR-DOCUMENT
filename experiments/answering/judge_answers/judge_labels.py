"""The published judge label of every answer: all 84 answer sets x 1,071 questions.

It joins the labels of rounds 1 to 6 with the same steps as sections 1 and 2 of score_seven_models.py,
in one function that other code can call: the results site (src/app/published.py) and
../retrieval_vs_answer/score_by_verdict.py.

    import judge_labels
    labels = judge_labels.all_labels()      # answer set -> question id -> label
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # this folder: the rounds and score_answers.py
sys.path.insert(0, str(HERE))
import score_answers as sa            # the labels of rounds 1 to 4 (the first 100 questions)


def read_json(path):
    """Read one JSON file, or stop with a message that names it."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing file: {path}. It is part of the committed results; restore it with git.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path} is not valid JSON ({error}).")


def all_labels():
    """Answer set -> question id -> the published label, for all 84 sets and 1,071 questions."""
    # Rounds 1 to 4 (first 100 questions), then round 5 (the other 971) for the 48 old sets.
    by_set = sa.labels_by_set(sa.load_rounds())
    first_100 = set(next(iter(by_set.values())))
    key5 = read_json(HERE / "round5" / "key.json")
    for number, batch in enumerate(key5["batches"], start=1):
        given = read_json(HERE / "round5" / f"labels_{number}.json")
        for qid in batch["new"]:
            for aid, names in key5["questions"][qid]["answers"].items():
                for name in names:
                    by_set[name][qid] = given[qid][aid]
    for qid, record in key5["questions"].items():
        if qid not in first_100:
            for name in record["no_answer"]:
                by_set[name][qid] = "no_answer"

    # Round 6: the 36 sets of the three newer models.
    key6 = read_json(HERE / "round6" / "key.json")
    for name in key6["answer_sets"]:
        by_set[name] = {}
    for number, batch in enumerate(key6["batches"], start=1):
        given = read_json(HERE / "round6" / f"labels_{number}.json")
        for qid in batch["new"]:
            for aid, names in key6["questions"][qid]["answers"].items():
                for name in names:
                    by_set[name][qid] = given[qid][aid]
    for qid, record in key6["questions"].items():
        for name, label in record["reused"].items():      # same text as an old answer: its label
            by_set[name][qid] = label
        for name in record["no_answer"]:                   # the exact "could not find" sentence
            by_set[name][qid] = "no_answer"
    return by_set
