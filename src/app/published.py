"""Read the published results that the site shows: the judge's scores, the retrieval checks and
the enrichment model choice. Everything here is read from committed files; nothing is computed
by a model.

It also rebuilds the published judge label of every answer (84 answer sets x 1,071 questions),
the same way experiments/answering/judge_answers/score_seven_models.py does, so a fresh judge run
can be compared with the published labels on the same questions.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                       # the project folder
EXPERIMENTS = ROOT / "experiments"
JUDGE = EXPERIMENTS / "answering" / "judge_answers"
SEVEN_MODELS = JUDGE / "seven_models.json"
RETRIEVAL_SCORES = EXPERIMENTS / "retrieval" / "compare_with_authors" / "scores.json"
COMPLETENESS = EXPERIMENTS / "retrieval" / "completeness"
ENRICHMENT_SCORES = EXPERIMENTS / "enrichment" / "evaluation" / "final_scores.json"

# Short model names, as the judge's tables use them (answer folder -> name).
MODEL_NAMES = {
    "Qwen3-32B": "Qwen3-32B",
    "Qwen3-32B-FP8": "Qwen3-32B-FP8",
    "Qwen3-30B-A3B": "Qwen3-30B-A3B",
    "Qwen3-8B": "Qwen3-8B",
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral 24B",
    "Qwen2.5-32B-Instruct": "Qwen2.5-32B",
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
}
LABELS = ["correct", "partly", "wrong", "no_answer"]
POINTS = {"correct": 1.0, "partly": 0.5, "wrong": 0.0, "no_answer": 0.0}
COMPLETENESS_RUNS = [f"{source}_{kind}" for kind in ["plain", "path", "enriched"]
                     for source in ["md", "docx", "pymupdf", "docling"]]


def read_json(path):
    """Read one JSON file, or stop with a message that names it."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing file: {path}. It is part of the committed results; restore it with git.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path} is not valid JSON ({error}).")


def model_of(answer_set):
    """'md/Qwen3-8B/plain_chunks_filtered' -> 'Qwen3-8B'."""
    folder = answer_set.split("/")[1]
    return MODEL_NAMES.get(folder, folder)


def chunks_of(answer_set):
    """'md/Qwen3-8B/chunks_with_path_filtered' -> 'with path'."""
    collection = answer_set.split("/")[2]
    if collection.startswith("plain_chunks"):
        return "plain"
    if collection.startswith("chunks_with_path"):
        return "with path"
    return "enriched"


def completeness_summary():
    """For each of the 12 retrieval runs: the share of questions whose top 5 chunks are complete,
    partial or missing (from the committed results.json files)."""
    rows = []
    for run in COMPLETENESS_RUNS:
        path = COMPLETENESS / run / "results.json"
        if not path.exists():
            continue
        verdicts = read_json(path)["questions"]
        source, kind = run.split("_")
        row = {"source": source, "chunks": {"path": "with path"}.get(kind, kind), "n": len(verdicts)}
        for verdict in ["complete", "partial", "missing"]:
            count = 0
            for value in verdicts.values():
                if value == verdict:
                    count += 1
            row[verdict] = round(100 * count / len(verdicts), 1)
        rows.append(row)
    return rows


def published_results():
    """Everything the pages show from the committed files, in one dict."""
    from src.app.gaps import choice_gaps                          # here, as these files import this one
    from src.app.retrieval_answers import retrieval_and_answers
    return {
        "answers": read_json(SEVEN_MODELS),
        "retrieval": read_json(RETRIEVAL_SCORES),
        "completeness": completeness_summary(),
        "enrichment": read_json(ENRICHMENT_SCORES),
        "joined": retrieval_and_answers(),
        "gaps": choice_gaps(),
    }


def published_labels():
    """Answer set -> question id -> the published judge label, for all 84 sets and 1,071 questions.
    The same steps as sections 1 and 2 of score_seven_models.py."""
    sys.path.insert(0, str(JUDGE))
    import score_answers as sa                     # the judge's own helpers (rounds 1 to 4)

    # Rounds 1 to 4 (first 100 questions), then round 5 (the other 971) for the 48 old sets.
    by_set = sa.labels_by_set(sa.load_rounds())
    first_100 = set(next(iter(by_set.values())))
    key5 = read_json(JUDGE / "round5" / "key.json")
    for number, batch in enumerate(key5["batches"], start=1):
        given = read_json(JUDGE / "round5" / f"labels_{number}.json")
        for qid in batch["new"]:
            for aid, names in key5["questions"][qid]["answers"].items():
                for name in names:
                    by_set[name][qid] = given[qid][aid]
    for qid, record in key5["questions"].items():
        if qid not in first_100:
            for name in record["no_answer"]:
                by_set[name][qid] = "no_answer"

    # Round 6: the 36 sets of the three newer models.
    key6 = read_json(JUDGE / "round6" / "key.json")
    for name in key6["answer_sets"]:
        by_set[name] = {}
    for number, batch in enumerate(key6["batches"], start=1):
        given = read_json(JUDGE / "round6" / f"labels_{number}.json")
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
