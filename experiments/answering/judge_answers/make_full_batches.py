"""Make the batches to judge ALL the questions that rounds 1 to 4 did not cover (round 5).

Rounds 1 to 4 judged 100 questions. This makes round 5: the other 971 questions, each with the
answers of all 48 answer sets. The judge's instructions (judge_prompt.md) and the labels are the
same as before.

It reuses the helper functions of make_answer_batches.py, so the answers are prepared the same way:
the Sources part is taken out, our "could not find" sentence is marked without the judge, the same
text from two answer sets is shown once, and the answers are shuffled and named a1, a2, ...

Two checks are built into every batch (the same idea as in rounds 1 to 4):
  - "repeat": the first question of the previous batch is judged again, to see if the judge gives
    the same labels twice.
  - "anchor": one of the 100 questions judged before is mixed in again, to see if the judge still
    gives the labels it gave in rounds 1 to 4. Its old labels are saved in key.json.

Run it from the project folder:
    python3 experiments/answering/judge_answers/make_full_batches.py
It writes round5/batch_1.txt, batch_2.txt, ... and round5/key.json.
"""

import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_answer_batches as mb      # the helpers that make_answer_batches.py already has
import score_answers as sa            # to read the labels of rounds 1 to 4

OUT = HERE / "round5"
SEED = 2032                           # fixed, so the same batches come out every time
ANSWERS_PER_BATCH = 200               # a batch is closed once it has about this many answers


def main():
    random.seed(SEED)

    # All 48 answer sets, and all the questions with their type and supporting facts.
    answer_sets = []
    for number in mb.ROUND_SETS:
        answer_sets.extend(mb.ROUND_SETS[number])
    info = {}
    for item in mb.load_json(mb.FACTS_FILE)["questions"]:
        info[item["id"]] = item
    all_ids = sorted(info)

    # The 100 questions judged in rounds 1 to 4, and the new ones (the rest).
    old_ids = sorted(mb.load_json(mb.RETRIEVAL_KEY)["questions"])
    new_ids = []
    for qid in all_ids:
        if qid not in old_ids:
            new_ids.append(qid)
    answers, cut_off = mb.load_answers(answer_sets, all_ids)

    # The labels of rounds 1 to 4: answer set -> question id -> label.
    old_labels = sa.labels_by_set(sa.load_rounds())

    # Prepare every question: what the judge reads (entries) and what we keep in the key (records).
    entries = {}
    records = {}
    for qid in all_ids:
        texts, written_by, no_answer = mb.collect(answer_sets, answers, qid)
        order = list(texts)
        random.shuffle(order)
        judge_answers = []
        what_is = {}              # answer id -> the answer sets that wrote it
        label_before = {}         # answer id -> its label in rounds 1 to 4 (old questions only)
        for i, same in enumerate(order, start=1):
            aid = f"a{i}"
            judge_answers.append({"aid": aid, "text": texts[same]})
            what_is[aid] = written_by[same]
            if qid in old_ids:
                first_set = written_by[same][0]
                label_before[aid] = old_labels[first_set][qid]
        facts = []
        for fact in info[qid]["supporting_facts"]:
            facts.append(fact["text"])
        entries[qid] = {"qid": qid, "type": info[qid]["type"], "question": info[qid]["question"],
                        "facts": facts, "answers": judge_answers}
        was_cut_off = []
        for name in answer_sets:
            if cut_off[name][qid]:
                was_cut_off.append(name)
        records[qid] = {"company": info[qid]["company"], "type": info[qid]["type"],
                        "question": info[qid]["question"], "facts": len(facts),
                        "answers": what_is, "no_answer": no_answer, "cut_off": was_cut_off}
        if qid in old_ids:
            records[qid]["label_before"] = label_before

    # Deal the new questions into batches of about 200 answers.
    random.shuffle(new_ids)
    batches = []
    current = []
    count = 0
    for qid in new_ids:
        if len(entries[qid]["answers"]) == 0:
            continue                      # nothing to judge (all answers were "could not find")
        current.append(qid)
        count = count + len(entries[qid]["answers"])
        if count >= ANSWERS_PER_BATCH:
            batches.append(current)
            current = []
            count = 0
    if current:
        if count < ANSWERS_PER_BATCH // 2 and batches:
            batches[-1].extend(current)   # a small rest joins the last batch
        else:
            batches.append(current)

    # Add the two checks to each batch: a repeat and an anchor.
    firsts = []
    for batch in batches:
        firsts.append(batch[0])           # the first new question of each batch, before anything is added
    anchor_order = list(old_ids)
    random.shuffle(anchor_order)
    key_batches = []
    OUT.mkdir(exist_ok=True)
    for b, batch in enumerate(batches):
        repeat = None
        if b > 0:
            repeat = firsts[b - 1]
        anchor = anchor_order[b % len(anchor_order)]
        questions = []
        for qid in batch:
            questions.append(entries[qid])
        if repeat:
            questions.append(entries[repeat])
        questions.append(entries[anchor])
        shown = sum(len(q["answers"]) for q in questions)
        mb.write_batch(OUT / f"batch_{b + 1}.txt", b + 1, questions)
        key_batches.append({"new": batch, "repeat": repeat, "anchor": anchor})
        print(f"batch_{b + 1}.txt: {len(questions)} questions, {shown} answers to judge")

    import json
    key = {"answer_sets": answer_sets, "questions": records, "batches": key_batches}
    (OUT / "key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # A summary.
    to_judge = 0
    no_answer = 0
    for qid in new_ids:
        to_judge = to_judge + len(entries[qid]["answers"])
        no_answer = no_answer + len(records[qid]["no_answer"])
    cut_in_batches = 0
    for qid in new_ids:
        cut_in_batches = cut_in_batches + len(records[qid]["cut_off"])
    print("new questions:", len(new_ids), "| batches:", len(batches))
    print("different answers the judge reads (new questions):", to_judge)
    print("'could not find' sentences marked without the judge:", no_answer)
    print("answers cut off by the token cap on the new questions (any answer set):", cut_in_batches)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
