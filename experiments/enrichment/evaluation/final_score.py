"""Work out each model's final score: the reading score and the rules score, joined at 70/30.

Run it from the project folder:  python3 experiments/enrichment/evaluation/final_score.py

It needs three files in this folder:
  - reading_scores.json : the reader's scores, by letter A to D, for all 50 chunks (format below)
  - reading_key.json    : which letter is which model (made by make_reading_pack.py)
  - rules_scores.json   : the rule scores (made by score_rules.py)

The key names the models, so the reading must be finished before it is opened. If
reading_scores.json does not have all the chunks yet, this script stops and does not open the key.

reading_scores.json looks like this (one entry per chunk id, one block per letter):

    {
      "<chunk id>": {
        "A": {"Sa": 2, "Sb": 1, "Sc": 2,  "Qa": 2, "Qb": 2, "Qc": 1,  "Ka": 2, "Kb": 2,  "Ra": 1, "Rb": 2,
              "reasons": {"Sb": "misses the price range", "Qc": "two questions ask the same thing", "Ra": "..."}},
        "B": {...}, "C": {...}, "D": {...}
      },
      ...
    }

Every score is 0, 1 or 2. Every score below 2 should have a reason (the script warns if one is missing).
The questions are the ones in README.md.

It writes final_scores.json, and prints a table.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

READING_WEIGHT = 0.7    # decided on 2 December 2026
RULES_WEIGHT = 0.3
LETTERS = "ABCD"

# The reading questions of each field (see README.md).
FIELD_QUESTIONS = {
    "summary": ["Sa", "Sb", "Sc"],
    "questions": ["Qa", "Qb", "Qc"],
    "keywords": ["Ka", "Kb"],
    "related_words": ["Ra", "Rb"],
}
ALL_QUESTIONS = [q for questions in FIELD_QUESTIONS.values() for q in questions]


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def check_scores(scores, key):
    """Stop with a clear message if the reading is not finished or a score is not valid."""
    missing_chunks = [cid for cid in key if cid not in scores]
    if missing_chunks:
        raise SystemExit(
            f"The reading is not finished: {len(key) - len(missing_chunks)} of {len(key)} chunks are scored.\n"
            "Not opening the key. Score every chunk first."
        )
    problems, no_reason = [], 0
    for cid in key:
        for letter in LETTERS:
            block = scores[cid].get(letter)
            if block is None:
                problems.append(f"{cid[-8:]} {letter}: no scores")
                continue
            for question in ALL_QUESTIONS:
                value = block.get(question)
                if value not in (0, 1, 2):
                    problems.append(f"{cid[-8:]} {letter} {question}: {value!r} (must be 0, 1 or 2)")
                elif value < 2 and question not in block.get("reasons", {}):
                    no_reason += 1
    if problems:
        shown = "\n  ".join(problems[:15])
        raise SystemExit(f"{len(problems)} problems in reading_scores.json, for example:\n  {shown}")
    return no_reason


def reading_scores(scores, key):
    """Each model's reading scores: per question (0 to 2), per field (0 to 100) and overall (0 to 100)."""
    models = sorted({model for letters in key.values() for model in letters.values()})
    per_question = {model: {q: [] for q in ALL_QUESTIONS} for model in models}
    for cid, letters in key.items():
        for letter, model in letters.items():          # the key is opened here, and only here
            for question in ALL_QUESTIONS:
                per_question[model][question].append(scores[cid][letter][question])

    result = {}
    for model in models:
        question_means = {q: sum(v) / len(v) for q, v in per_question[model].items()}
        # A field is the average of its questions, as a share of 2: 0 to 100.
        fields = {
            field: round(100 * sum(question_means[q] for q in questions) / len(questions) / 2, 1)
            for field, questions in FIELD_QUESTIONS.items()
        }
        result[model] = {
            "fields": fields,
            "reading_score": round(sum(fields.values()) / len(fields), 1),
            "question_means": {q: round(m, 2) for q, m in question_means.items()},
        }
    return result


def main():
    scores_file = HERE / "reading_scores.json"
    if not scores_file.exists():
        raise SystemExit("reading_scores.json is not there yet. Do the reading first.")
    scores = load("reading_scores.json")
    key = load("reading_key.json")

    no_reason = check_scores(scores, key)     # stops here if the reading is not finished
    reading = reading_scores(scores, key)
    rules = load("rules_scores.json") if (HERE / "rules_scores.json").exists() else {}

    final = {}
    for model, r in reading.items():
        rule = rules.get(model, {})
        rules_score = rule.get("rules_score")
        thinking_off = rule.get("thinking_off", True)
        final_score = None
        if rules_score is not None:
            final_score = round(READING_WEIGHT * r["reading_score"] + RULES_WEIGHT * rules_score, 1)
        final[model] = {
            "final_score": final_score,
            "reading_score": r["reading_score"],
            "rules_score": rules_score,
            "reading_fields": r["fields"],
            "rules_fields": rule.get("fields"),
            "reading_question_means": r["question_means"],
            "thinking_off": thinking_off,
            "valid": thinking_off,        # a run where thinking was not off is not valid
        }

    (HERE / "final_scores.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")

    show = lambda v: "  -  " if v is None else f"{v:5.1f}"
    print(f"{'model':38} reading  rules   FINAL   (reading: summary questions keywords related)")
    ranked = sorted(final.items(), key=lambda item: -(item[1]["final_score"] or item[1]["reading_score"] / 100))
    for model, s in ranked:
        f = s["reading_fields"]
        note = "" if s["valid"] else "   INVALID: thinking was not off"
        print(
            f"{model:38} {show(s['reading_score'])}  {show(s['rules_score'])}  {show(s['final_score'])}"
            f"   ({show(f['summary'])} {show(f['questions'])} {show(f['keywords'])} {show(f['related_words'])}){note}"
        )
    if any(s["rules_score"] is None for s in final.values()):
        print("The rules score is missing for some models. Run score_rules.py when all results are in.")
    if no_reason:
        print(f"WARNING: {no_reason} scores below 2 have no reason written down.")
    print("wrote final_scores.json")


if __name__ == "__main__":
    main()
