"""Make the batches for the answer judge (Claude Sonnet, instructions in judge_prompt.md).

We score the answers on the same 100 questions as the retrieval check
(experiments/retrieval/compare_with_authors), so each answer can be linked to the chunk labels
we already have from there.

  Round 1: the md answers (10 answer sets).
  Round 2: the DOCX and PDF answers with plain and with-path chunks (12 answer sets).
  Round 3: the answers that came later (10 answer sets): the DOCX and PDF answers with enriched
           chunks, and Qwen2.5-7B's DOCX answers and its PDF (pymupdf) plain answers.
From round 2 on, an answer with the same text as an answer judged in an earlier round keeps that
label and is not judged again. For each question, two answers of round 1 are mixed in again as
"anchors" (one the judge called correct, if there is one, and one it did not), to check that the
later rounds judge the same way as round 1.

For each question the judge reads the question, the benchmark's supporting facts, and the answers
of every answer set, shuffled and renamed a1, a2, ... so it cannot tell which model or which
chunks wrote which answer. Before that:
  - the "(Sources: [1], [3])" part is taken out, so the judge reads only the answer itself
  - an answer that is only our "could not find" sentence gets "no answer" here, without the judge
  - the same answer written by two answer sets is shown once

The questions are split into 5 batches, and 2 questions of each batch are judged again in the
next batch, to check that the judge answers the same way twice.

Run it from the project folder, one round at a time, after the rounds before it are judged:
    python3 experiments/answering/judge_answers/make_answer_batches.py 1
    python3 experiments/answering/judge_answers/make_answer_batches.py 2
    python3 experiments/answering/judge_answers/make_answer_batches.py 3

Each round writes into its own folder (round1/, round2/, ...):
    batch_1.txt ... batch_5.txt : what the judge reads
    key.json                    : which answer sets wrote each answer, and the "no answer" ones
"""

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                   # the project folder
RETRIEVAL_KEY = ROOT / "experiments" / "retrieval" / "compare_with_authors" / "round1" / "key.json"
FACTS_FILE = ROOT / "data" / "retrieval" / "company_filter" / "enriched_chunks_filtered_reranked_top5.json"
ANSWERS = ROOT / "data" / "answers"

NO_ANSWER = "I could not find the answer in the provided documents."
LABELS = ["correct", "partly", "wrong", "no_answer"]
BATCHES = 5
JUDGED_TWICE_PER_BATCH = 2
ANCHORS_PER_QUESTION = 2
SEEDS = {1: 2028, 2: 2029, 3: 2030, 4: 2031}      # fixed seeds, so the same batches come out every time

# The answer sets of each round, as <document type>/<model>/<collection> in data/answers.
# All with the company filter.
ROUND_SETS = {
    # Round 1: md. Qwen3-32B's plain and with-path sets were not ready yet.
    1: [
        "md/Mistral-Small-3.2-24B-Instruct-2506/plain_chunks_filtered",
        "md/Mistral-Small-3.2-24B-Instruct-2506/chunks_with_path_filtered",
        "md/Mistral-Small-3.2-24B-Instruct-2506/enriched_chunks_filtered_reranked",
        "md/Qwen2.5-32B-Instruct/plain_chunks_filtered",
        "md/Qwen2.5-32B-Instruct/chunks_with_path_filtered",
        "md/Qwen2.5-32B-Instruct/enriched_chunks_filtered_reranked",
        "md/Qwen2.5-7B-Instruct/plain_chunks_filtered",
        "md/Qwen2.5-7B-Instruct/chunks_with_path_filtered",
        "md/Qwen2.5-7B-Instruct/enriched_chunks_filtered_reranked",
        "md/Qwen3-32B/enriched_chunks_filtered_reranked",
    ],
    # Round 2: DOCX and the two PDF parsers, plain and with path.
    2: [
        "docx/Mistral-Small-3.2-24B-Instruct-2506/plain_chunks_docx_filtered",
        "docx/Mistral-Small-3.2-24B-Instruct-2506/chunks_with_path_docx_filtered",
        "docx/Qwen2.5-32B-Instruct/plain_chunks_docx_filtered",
        "docx/Qwen2.5-32B-Instruct/chunks_with_path_docx_filtered",
        "pdf_pymupdf/Mistral-Small-3.2-24B-Instruct-2506/plain_chunks_pymupdf_filtered",
        "pdf_pymupdf/Mistral-Small-3.2-24B-Instruct-2506/chunks_with_path_pymupdf_filtered",
        "pdf_pymupdf/Qwen2.5-32B-Instruct/plain_chunks_pymupdf_filtered",
        "pdf_pymupdf/Qwen2.5-32B-Instruct/chunks_with_path_pymupdf_filtered",
        "pdf_docling/Mistral-Small-3.2-24B-Instruct-2506/plain_chunks_docling_filtered",
        "pdf_docling/Mistral-Small-3.2-24B-Instruct-2506/chunks_with_path_docling_filtered",
        "pdf_docling/Qwen2.5-32B-Instruct/plain_chunks_docling_filtered",
        "pdf_docling/Qwen2.5-32B-Instruct/chunks_with_path_docling_filtered",
    ],
    # Round 3: the answer sets that came later.
    3: [
        "docx/Mistral-Small-3.2-24B-Instruct-2506/enriched_chunks_docx_filtered_reranked",
        "docx/Qwen2.5-32B-Instruct/enriched_chunks_docx_filtered_reranked",
        "pdf_pymupdf/Mistral-Small-3.2-24B-Instruct-2506/enriched_chunks_pymupdf_filtered_reranked",
        "pdf_pymupdf/Qwen2.5-32B-Instruct/enriched_chunks_pymupdf_filtered_reranked",
        "pdf_docling/Mistral-Small-3.2-24B-Instruct-2506/enriched_chunks_docling_filtered_reranked",
        "pdf_docling/Qwen2.5-32B-Instruct/enriched_chunks_docling_filtered_reranked",
        "docx/Qwen2.5-7B-Instruct/plain_chunks_docx_filtered",
        "docx/Qwen2.5-7B-Instruct/chunks_with_path_docx_filtered",
        "docx/Qwen2.5-7B-Instruct/enriched_chunks_docx_filtered_reranked",
        "pdf_pymupdf/Qwen2.5-7B-Instruct/plain_chunks_pymupdf_filtered",
    ],
    # Round 4: the last 16 sets. Qwen3-32B's plain and with-path md sets and all its DOCX and PDF
    # sets, and Qwen2.5-7B's PyMuPDF with-path and enriched sets and all its Docling sets.
    4: [
        "md/Qwen3-32B/plain_chunks_filtered",
        "md/Qwen3-32B/chunks_with_path_filtered",
        "docx/Qwen3-32B/plain_chunks_docx_filtered",
        "docx/Qwen3-32B/chunks_with_path_docx_filtered",
        "docx/Qwen3-32B/enriched_chunks_docx_filtered_reranked",
        "pdf_pymupdf/Qwen3-32B/plain_chunks_pymupdf_filtered",
        "pdf_pymupdf/Qwen3-32B/chunks_with_path_pymupdf_filtered",
        "pdf_pymupdf/Qwen3-32B/enriched_chunks_pymupdf_filtered_reranked",
        "pdf_docling/Qwen3-32B/plain_chunks_docling_filtered",
        "pdf_docling/Qwen3-32B/chunks_with_path_docling_filtered",
        "pdf_docling/Qwen3-32B/enriched_chunks_docling_filtered_reranked",
        "pdf_pymupdf/Qwen2.5-7B-Instruct/chunks_with_path_pymupdf_filtered",
        "pdf_pymupdf/Qwen2.5-7B-Instruct/enriched_chunks_pymupdf_filtered_reranked",
        "pdf_docling/Qwen2.5-7B-Instruct/plain_chunks_docling_filtered",
        "pdf_docling/Qwen2.5-7B-Instruct/chunks_with_path_docling_filtered",
        "pdf_docling/Qwen2.5-7B-Instruct/enriched_chunks_docling_filtered_reranked",
    ],
}

# The Sources part of an answer: "(Sources: [1], [3])", "Sources: [2] and [4]", "**Sources:** [1, 5]" ...
REF = r"\[\d+(?:\s*,\s*\d+)*\]"                      # [1] or [1, 3]
BETWEEN = r"[\s,;&]*(?:and)?[\s,;&]*"                # what can stand between two refs
SOURCES = re.compile(r"\(?\**sources?\**\s*:\**\s*" + REF + "(?:" + BETWEEN + REF + r")*\s*\)?", re.IGNORECASE)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def without_sources(answer):
    """The answer with its Sources part taken out."""
    return SOURCES.sub("", answer).strip()


def same_text(text):
    """The text with spaces and capitals evened out, to spot the same answer twice."""
    return re.sub(r"\s+", " ", text).strip().lower()


def load_answers(answer_sets, question_ids):
    """Answer set -> question id -> the answer, and whether that answer was cut off.
    Stops if a set has no answer for a question."""
    answers = {}
    cut_off = {}
    for name in answer_sets:
        answers[name] = {}
        cut_off[name] = {}
        for a in load_json(ANSWERS / (name + "_answers.json"))["answers"]:
            answers[name][a["id"]] = a["answer"]
            # "stop" means the model finished on its own.
            # Anything else ("length") means it ran into the 600-token cap.
            cut_off[name][a["id"]] = a.get("finish_reason") != "stop"
        missing = [qid for qid in question_ids if qid not in answers[name]]
        if missing:
            raise SystemExit(f"{name} has no answer for {len(missing)} of the questions")
    return answers, cut_off


def collect(answer_sets, answers, qid):
    """Put the answers of one question together: the same text is kept once.
    Returns three things:
      texts      : evened-out text -> the answer as the judge reads it
      written_by : evened-out text -> the answer sets that wrote it
      no_answer  : the answer sets that only said our "could not find" sentence"""
    texts = {}
    written_by = {}
    no_answer = []
    for name in answer_sets:
        text = without_sources(answers[name][qid])
        if text == NO_ANSWER or text == "":
            no_answer.append(name)
            continue
        same = same_text(text)
        if same not in texts:
            texts[same] = text
            written_by[same] = []
        written_by[same].append(name)
    return texts, written_by, no_answer


def read_labels(folder, key):
    """The judge's labels: question id -> answer id (a1, a2, ...) -> label.
    A question judged twice keeps its labels from the first batch it is in.
    Also returns every set of labels a question got, to check the judge answers the same way twice."""
    labels = {}
    every_copy = {}
    for b, question_ids in enumerate(key["batches"], start=1):
        batch_labels = load_json(folder / f"labels_{b}.json")
        for qid in question_ids:
            given = batch_labels.get(qid, {})
            q = key["questions"][qid]
            for aid in list(q["answers"]) + list(q.get("anchors", {})):
                if given.get(aid) not in LABELS:
                    raise SystemExit(f"labels_{b}.json has no good label for {qid} {aid}")
            every_copy.setdefault(qid, []).append(given)
            if qid not in labels:
                labels[qid] = given
    return labels, every_copy


def earlier_answers(question_ids, number):
    """The answers judged in the rounds before this one:
    question id -> evened-out text -> (round, answer id, text, label).
    If a text was judged in more than one round, the first round is kept."""
    old = {}
    for qid in question_ids:
        old[qid] = {}
    for earlier in range(1, number):
        folder = HERE / f"round{earlier}"
        key = load_json(folder / "key.json")
        labels, _ = read_labels(folder, key)
        answers, _ = load_answers(key["answer_sets"], question_ids)
        for qid in question_ids:
            texts, written_by, _ = collect(key["answer_sets"], answers, qid)
            # Find each judged answer id by the answer sets that wrote it.
            for aid, names in key["questions"][qid]["answers"].items():
                for same in texts:
                    if written_by[same] == names and same not in old[qid]:
                        old[qid][same] = (earlier, aid, texts[same], labels[qid][aid])
    return old


def pick_anchors(old_answers, taken):
    """Up to 2 answers of round 1 to judge again: one the judge called correct and one it did not
    (or two of one kind, if that is all there is). Texts in `taken` (already in this round) are skipped."""
    called_correct = []
    called_other = []
    for same in sorted(old_answers):
        earlier, aid, text, label = old_answers[same]
        if earlier != 1 or same in taken:
            continue
        if label == "correct":
            called_correct.append(same)
        else:
            called_other.append(same)
    if called_correct and called_other:
        return random.sample(called_correct, 1) + random.sample(called_other, 1)
    pool = called_correct + called_other
    return random.sample(pool, min(ANCHORS_PER_QUESTION, len(pool)))


def split_into_batches(question_ids):
    """Deal the questions into 5 batches (every 5th question), then copy the first 2 questions
    of each batch to the end of the next batch (the last batch gives its 2 to the first)."""
    batches = []
    for b in range(BATCHES):
        batches.append(question_ids[b::BATCHES])
    judged_twice = []
    for b in range(BATCHES):
        again = batches[b][:JUDGED_TWICE_PER_BATCH]
        judged_twice.extend(again)
        next_batch = (b + 1) % BATCHES
        batches[next_batch] = batches[next_batch] + again
    return batches, judged_twice


def write_batch(path, number, questions):
    """Write one batch as the plain text file the judge reads."""
    lines = [f"JUDGE BATCH {number}: {len(questions)} questions", ""]
    for q in questions:
        lines.append("=" * 70)
        lines.append(f"QUESTION {q['qid']} ({q['type']}): {q['question']}")
        lines.append("SUPPORTING FACTS:")
        for i, fact in enumerate(q["facts"], start=1):
            lines.append(f"  [F{i}] {fact}")
        lines.append(f"ANSWERS TO JUDGE ({len(q['answers'])}):")
        for answer in q["answers"]:
            lines.append(f"----- ANSWER {answer['aid']} -----")
            lines.append(answer["text"])
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    number = 1
    if len(sys.argv) > 1:
        number = int(sys.argv[1])
    answer_sets = ROUND_SETS[number]
    out = HERE / f"round{number}"
    random.seed(SEEDS[number])

    # The same 100 questions as the retrieval check, with their type and supporting facts.
    question_ids = sorted(load_json(RETRIEVAL_KEY)["questions"])
    info = {}
    for item in load_json(FACTS_FILE)["questions"]:
        info[item["id"]] = item
    answers, cut_off = load_answers(answer_sets, question_ids)
    old = {}
    if number > 1:
        old = earlier_answers(question_ids, number)

    key = {"answer_sets": answer_sets, "questions": {}}
    batch_questions = {}
    for qid in question_ids:
        texts, written_by, no_answer = collect(answer_sets, answers, qid)

        # Which answer sets were cut off on this question.
        was_cut_off = []
        for name in answer_sets:
            if cut_off[name][qid]:
                was_cut_off.append(name)

        # From round 2 on: an answer with the same text as one judged in an earlier round keeps
        # that label, and two other answers of round 1 are judged again as anchors.
        same_as_earlier = []         # one entry per text: the earlier round, its answer id, the sets of this round
        anchor_texts = []
        if number > 1:
            taken = set(texts)
            for same in list(texts):
                if same in old[qid]:
                    earlier, aid, text, label = old[qid][same]
                    same_as_earlier.append({"round": earlier, "aid": aid, "sets": written_by[same]})
                    del texts[same]
                    del written_by[same]
            anchor_texts = pick_anchors(old[qid], taken)
            for same in anchor_texts:
                texts[same] = old[qid][same][2]

        # Shuffle the answers and name them a1, a2, ...
        order = list(texts)
        random.shuffle(order)
        judge_answers = []
        what_is = {}
        anchors = {}                 # answer id in this round -> its answer id in round 1
        for i, same in enumerate(order, start=1):
            aid = f"a{i}"
            judge_answers.append({"aid": aid, "text": texts[same]})
            if same in anchor_texts:
                anchors[aid] = old[qid][same][1]
            else:
                what_is[aid] = written_by[same]

        item = info[qid]
        facts = []
        for fact in item["supporting_facts"]:
            facts.append(fact["text"])
        batch_questions[qid] = {"qid": qid, "type": item["type"], "question": item["question"],
                                "facts": facts, "answers": judge_answers}
        key["questions"][qid] = {
            "company": item["company"],
            "type": item["type"],
            "question": item["question"],
            "facts": len(facts),
            "answers": what_is,
            "no_answer": no_answer,
            "cut_off": was_cut_off,
        }
        if number > 1:
            key["questions"][qid]["same_as_earlier"] = same_as_earlier
            key["questions"][qid]["anchors"] = anchors

    # Only questions with something to judge go into the batches, in a shuffled order.
    to_judge = [qid for qid in question_ids if batch_questions[qid]["answers"]]
    random.shuffle(to_judge)
    key["batches"], key["judged_twice"] = split_into_batches(to_judge)

    out.mkdir(exist_ok=True)
    for b, batch in enumerate(key["batches"], start=1):
        questions = [batch_questions[qid] for qid in batch]
        write_batch(out / f"batch_{b}.txt", b, questions)
        print(f"batch_{b}.txt: {len(questions)} questions, {sum(len(q['answers']) for q in questions)} answers to judge")
    (out / "key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # A summary of what happened to the answers.
    total = len(question_ids) * len(answer_sets)
    no_answer = 0
    judged = 0
    shown = 0
    kept = 0
    anchors = 0
    for q in key["questions"].values():
        no_answer += len(q["no_answer"])
        for names in q["answers"].values():
            judged += len(names)
        shown += len(q["answers"])
        for entry in q.get("same_as_earlier", []):
            kept += len(entry["sets"])
        anchors += len(q.get("anchors", {}))
    print("questions:", len(question_ids), "| with nothing to judge:", len(question_ids) - len(to_judge))
    print("answers:", total, "| 'no answer' without the judge:", no_answer, "| to judge:", judged,
          "| shown once after merging the same text:", shown)
    if number > 1:
        print("answers with the same text as in an earlier round (label kept):", kept, "| anchors from round 1:", anchors)

    # Answers the judge will read that stop mid-sentence because of the token cap.
    cut_in_batches = 0
    for qid in to_judge:
        cut_in_batches = cut_in_batches + len(key["questions"][qid]["cut_off"])
    print("answers cut off by the token cap, inside the batches:", cut_in_batches)
    if cut_in_batches > 0:
        print("  NOTE: these stop mid-sentence - leave them out of the final score or judge them apart.")
    print("wrote", out)


if __name__ == "__main__":
    main()
