"""Join each answer with how complete its retrieved chunks were, to show how retrieval guides the answer.

The retrieval judge labelled, for every question and each of the 12 retrieval runs (4 sources x
3 chunk types), whether the top 5 chunks hold all of the supporting facts (complete), part of them
(partial) or none (missing): experiments/retrieval/completeness/<run>/results.json. Every answer set
was written from one of those runs, so each answer gets the verdict of its own retrieval. The answer
labels are the published judge labels (../judge_answers/judge_labels.py, rounds 1 to 6).

From that this script works out, all from committed files:
  - per chunk type: for complete / partial / missing retrieval, how the answers were labelled
  - per chunk type and pooled: each model's score for complete / partial / missing retrieval
  - with complete retrieval only: each model's score, the score by question type, and the gap
    between two models on the very same chunks (so the gap is the model, not the retrieval)
  - three questions where every model had complete chunks, yet some answered well and some did not
Scores are out of 100 (correct + half of partly). Intervals are 95% bootstrap intervals over the questions.

Run it with:  python experiments/answering/retrieval_vs_answer/score_by_verdict.py
It writes results.json next to itself (the results site shows it on its Chunk types and Beyond
retrieval pages). Running it again writes the same file.
"""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                   # the project folder
COMPLETENESS = ROOT / "experiments" / "retrieval" / "completeness"
FACTS_FILE = ROOT / "output" / "retrieval" / "md" / "enriched_chunks_reranked_top5.json"
ANSWERS = ROOT / "output" / "answers"
OUT = HERE / "results.json"
sys.path.insert(0, str(ROOT / "experiments" / "answering" / "judge_answers"))
from judge_labels import all_labels, read_json           # noqa: E402  (the published labels)

LABELS = ["correct", "partly", "wrong", "no_answer"]
POINTS = {"correct": 1.0, "partly": 0.5, "wrong": 0.0, "no_answer": 0.0}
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
CHUNKS = ["plain", "with path", "enriched"]
VERDICTS = ["complete", "partial", "missing"]
MODELS = list(MODEL_NAMES.values())
# Answer format folder -> source name of the completeness runs, and chunk type -> run suffix.
SOURCE_OF_FORMAT = {"md": "md", "docx": "docx", "pdf_pymupdf": "pymupdf", "pdf_docling": "docling"}
RUN_OF_CHUNKS = {"plain": "plain", "with path": "path", "enriched": "enriched"}
# Model pairs compared on the same complete chunks: (first, second, what differs).
PAIRS = [
    ("Qwen3-8B", "Qwen2.5-7B", "newer generation, same size (8B and 7B)"),
    ("Qwen3-32B", "Qwen2.5-32B", "newer generation, same size (32B)"),
    ("Qwen3-32B", "Qwen3-8B", "4 times bigger, same generation"),
]
DRAWS = 1000
SEED = 13
MIN_TYPE_QUESTIONS = 20          # question types with fewer questions are left out of that table

# Questions where every model read complete chunks (Markdown, enriched) and the answers still differ.
# 'chunks' are the ranks (1 to 5) of the retrieved chunks that hold the facts; 'note' says what it took.
EXAMPLES = [
    {"id": "q0151", "title": "Reading a table under its heading", "chunks": [1],
     "note": "All four rows sit under the heading North Surat, but only two addresses contain the word "
             "'North'. Two models counted the rows and said 4; four counted the word and said 2."},
    {"id": "q0171", "title": "Giving every fact, not just the first", "chunks": [1],
     "note": "Central Patna has two branches, each with its own IFSC code. Two models gave both; "
             "the other five stopped after the first."},
    {"id": "q0190", "title": "Putting two chunks together", "chunks": [1, 2],
     "note": "The fee is in one chunk and the two free years are in another. Three models joined them; four "
             "read only the fee. (Qwen3-30B-A3B also added the 'could not find' sentence at the end, a habit "
             "of that model; the judge still called the answer correct.)"},
]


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


def verdict_of_set(name, verdicts):
    """Question id -> completeness verdict of the retrieval this answer set was written from."""
    format_name = name.split("/")[0]
    run = SOURCE_OF_FORMAT[format_name] + "_" + RUN_OF_CHUNKS[chunks_of(name)]
    return verdicts[run]


def read_verdicts():
    """Run name ('md_plain', ...) -> question id -> complete / partial / missing."""
    verdicts = {}
    for source in SOURCE_OF_FORMAT.values():
        for kind in RUN_OF_CHUNKS.values():
            run = f"{source}_{kind}"
            verdicts[run] = read_json(COMPLETENESS / run / "results.json")["questions"]
    return verdicts


def interval(per_question):
    """95% bootstrap interval, out of 100, from question id -> list of points. The questions are drawn
    with repeats and each draw is scored over all its answers, like the score itself."""
    totals = []
    for points in per_question.values():
        totals.append((sum(points), len(points)))
    if not totals:
        return None, None
    rng = random.Random(SEED)
    draws = []
    for _ in range(DRAWS):
        sample = rng.choices(totals, k=len(totals))
        points = 0.0
        count = 0
        for question_points, question_count in sample:
            points += question_points
            count += question_count
        draws.append(points / count)
    draws.sort()
    return round(100 * draws[int(0.025 * DRAWS)], 1), round(100 * draws[int(0.975 * DRAWS)], 1)


class Group:
    """The answers of one group (for example: enriched chunks, complete retrieval)."""

    def __init__(self):
        self.labels = {label: 0 for label in LABELS}
        self.by_question = {}

    def add(self, qid, label):
        self.labels[label] += 1
        self.by_question.setdefault(qid, []).append(POINTS[label])

    def summary(self, with_interval=True):
        """Answers, questions, score, its 95% interval (unless with_interval is False) and label shares."""
        total = sum(self.labels.values())
        if total == 0:
            return {"answers": 0, "questions": 0, "score": None, "low": None, "high": None, "shares": {}}
        points = 0.0
        for label, count in self.labels.items():
            points += POINTS[label] * count
        low, high = interval(self.by_question) if with_interval else (None, None)
        shares = {label: round(100 * count / total, 1) for label, count in self.labels.items()}
        return {"answers": total, "questions": len(self.by_question), "score": round(100 * points / total, 1),
                "low": low, "high": high, "shares": shares}


def partner_set(labels, name, model):
    """The answer set of another model with the same format and chunk type as this one."""
    for other in labels:
        if model_of(other) == model and other.split("/")[0] == name.split("/")[0] \
                and chunks_of(other) == chunks_of(name):
            return other
    raise ValueError(f"No answer set of {model} next to {name}")


def paired_gap(labels, verdicts, first, second, chunks=None):
    """First model minus second model on the same chunks: for every (format, chunk type, question) whose
    retrieval was complete (both models read the very same chunks), the difference in points.
    With its 95% interval and the number of answer pairs."""
    diffs_by_question = {}
    for name in sorted(labels):
        if model_of(name) != first or (chunks and chunks_of(name) != chunks):
            continue
        other = partner_set(labels, name, second)
        verdict = verdict_of_set(name, verdicts)
        for qid, label in labels[name].items():
            if verdict[qid] == "complete":
                diff = POINTS[label] - POINTS[labels[other][qid]]
                diffs_by_question.setdefault(qid, []).append(diff)
    all_diffs = [d for diffs in diffs_by_question.values() for d in diffs]
    low, high = interval(diffs_by_question)
    return {"gap": round(100 * sum(all_diffs) / len(all_diffs), 1), "low": low, "high": high,
            "pairs": len(all_diffs)}


def same_chunk_gaps(labels, verdicts):
    """The PAIRS compared on the same complete chunks: over all chunk types and for each one."""
    rows = []
    for first, second, what in PAIRS:
        row = {"a": first, "b": second, "what": what, "all": paired_gap(labels, verdicts, first, second)}
        row["by_chunks"] = {c: paired_gap(labels, verdicts, first, second, c) for c in CHUNKS}
        rows.append(row)
    return rows


def answer_texts(name):
    """Question id -> answer text of one answer set ('md/Qwen3-8B/enriched_chunks_filtered_reranked')."""
    format_name, folder, collection = name.split("/")
    path = ANSWERS / format_name / folder / (collection + "_answers.json")
    return {a["id"]: a["answer"] for a in read_json(path)["answers"]}


def examples(labels, verdicts):
    """The EXAMPLES with the question, the chunks that hold the facts, and the 7 answers with their labels.
    A question is left out if its retrieval was not complete (then it would not show what it should)."""
    sets = {model_of(n): n for n in labels if n.startswith("md/") and chunks_of(n) == "enriched"}
    questions = {q["id"]: q for q in read_json(FACTS_FILE)["questions"]}
    texts = {model: answer_texts(sets[model]) for model in MODELS}
    out = []
    for example in EXAMPLES:
        qid = example["id"]
        if qid not in questions or verdicts["md_enriched"].get(qid) != "complete":
            continue
        q = questions[qid]
        chunks = [{"path": q["retrieved"][rank - 1]["path"], "text": q["retrieved"][rank - 1]["text"]}
                  for rank in example["chunks"]]
        answers = [{"model": m, "label": labels[sets[m]][qid], "text": texts[m][qid]} for m in MODELS]
        out.append({"id": qid, "title": example["title"], "note": example["note"], "type": q["type"],
                    "company": q["company"], "question": q["question"], "chunks": chunks, "answers": answers})
    return out


def retrieval_and_answers():
    """Everything the results site's Chunk types and Beyond retrieval pages show, in one dict."""
    labels = all_labels()
    verdicts = read_verdicts()
    by_verdict = {(c, v): Group() for c in CHUNKS for v in VERDICTS}       # all models and formats
    by_model = {(c, v, m): Group() for c in CHUNKS for v in VERDICTS for m in MODELS}
    model_verdict = {(m, v): Group() for m in MODELS for v in VERDICTS}    # all chunk types
    complete_type = {}                                                     # complete retrieval, by question type
    question_type = {q["id"]: q["type"] for q in read_json(FACTS_FILE)["questions"]}
    question_share = {(c, v): 0 for c in CHUNKS for v in VERDICTS}
    for name, by_question in labels.items():
        chunks, model = chunks_of(name), model_of(name)
        verdict = verdict_of_set(name, verdicts)
        for qid, label in by_question.items():
            v = verdict[qid]
            by_verdict[(chunks, v)].add(qid, label)
            by_model[(chunks, v, model)].add(qid, label)
            model_verdict[(model, v)].add(qid, label)
            if v == "complete":
                complete_type.setdefault(question_type[qid], Group()).add(qid, label)
    # Share of questions per verdict, averaged over the 4 sources of each chunk type.
    for c in CHUNKS:
        for source in SOURCE_OF_FORMAT.values():
            run = verdicts[source + "_" + RUN_OF_CHUNKS[c]]
            for v in run.values():
                question_share[(c, v)] += 100 / (4 * len(run))
    chunk_rows = {}
    for c in CHUNKS:
        chunk_rows[c] = {
            "verdicts": {v: dict(by_verdict[(c, v)].summary(), question_share=round(question_share[(c, v)], 1))
                         for v in VERDICTS},
            "models": {m: {v: by_model[(c, v, m)].summary(with_interval=False)["score"] for v in VERDICTS}
                       for m in MODELS},
        }
    complete_answers = sum(by_verdict[(c, "complete")].summary(with_interval=False)["answers"] for c in CHUNKS)
    by_type = []
    for question_type_name, group in complete_type.items():
        if len(group.by_question) >= MIN_TYPE_QUESTIONS:
            by_type.append((question_type_name, group.summary()))
    by_type.sort(key=lambda item: -item[1]["score"])
    return {
        "chunks": chunk_rows,
        "complete_by_model": {m: model_verdict[(m, "complete")].summary() for m in MODELS},
        "model_by_verdict": {m: {v: model_verdict[(m, v)].summary(with_interval=False)["score"] for v in VERDICTS}
                             for m in MODELS},
        "complete_answers": complete_answers,
        "all_answers": sum(len(by_question) for by_question in labels.values()),
        "same_chunk_gaps": same_chunk_gaps(labels, verdicts),
        "complete_by_type": dict(by_type),
        "examples": examples(labels, verdicts),
    }


def main():
    """Work everything out, write results.json and print the main numbers."""
    results = retrieval_and_answers()
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{results['all_answers']} answers, {results['complete_answers']} with complete retrieval")
    for c in CHUNKS:
        scores = ", ".join(f"{v} {results['chunks'][c]['verdicts'][v]['score']}" for v in VERDICTS)
        print(f"  {c}: {scores}")
    print(f"Written to {OUT}")


if __name__ == "__main__":
    main()
