# Scoring the answers with a judge

The benchmark (RAG-Multi-Corpus) has no reference answers. For each question it only gives the
supporting facts: the passages of the company's documents that hold the answer. So a judge read
each answer next to the supporting facts and labelled it. Done on 8 December 2026.

## How

1. The questions: the same 100 as the retrieval check (`experiments/retrieval/compare_with_authors`),
   25 for each of ZX Bank, Cendara University, Aventro Motors and Velvera Technologies. With the same
   questions, each md answer can be linked to the chunk labels of that check. Cloudway 24 is not in them.
2. The answers: all with the company filter, from `output/answers/<format>/<model>/<collection>_answers.json`,
   judged in three rounds as they came in:
   - Round 1: md. Mistral 24B, Qwen2.5-32B and Qwen2.5-7B with plain, with-path and enriched chunks,
     and Qwen3-32B with enriched chunks: 10 answer sets.
   - Round 2: DOCX, PDF parsed with PyMuPDF, and PDF parsed with Docling. Mistral 24B and Qwen2.5-32B
     with plain and with-path chunks: 12 answer sets.
   - Round 3: the sets that came later. The enriched DOCX and PDF sets of Mistral 24B and Qwen2.5-32B,
     Qwen2.5-7B's three DOCX sets, and its PyMuPDF plain set: 10 answer sets.
3. `make_answer_batches.py N` gets round N ready for the judge:
   - it takes out the Sources part ("(Sources: [1], [3])"), so the judge reads only the answer
   - an answer that is only our "could not find" sentence is labelled `no_answer` there, without the judge
   - the same answer written by two sets is shown once
   - from round 2 on, an answer with the same text as one judged in an earlier round keeps that
     label, and for each question 2 answers of round 1 are judged again ("anchors"), to check that
     the later rounds judge the same way as round 1
   - the answers of a question are shuffled and renamed a1, a2, ...
4. The judge was Claude Sonnet, run as one Claude Code agent per batch (5 batches per round). For
   each question it read the question, its type, the supporting facts and the answers, and gave every
   answer one label: `correct`, `partly`, `wrong` or `no_answer`. The exact instructions are in
   `judge_prompt.md`, the same for every round. It was not told which model, which format or which
   chunks wrote which answer, and it is not one of the models it judged.
5. `score_answers.py` gives each answer set a score: the correct answers plus half of the partly
   ones, out of 100. Each difference comes with a 95% interval (bootstrap over the questions, as in
   the retrieval check).

What happened to the answers in each round:

| Round | Answer sets | Answers | Our "could not find" sentence | Same text as an earlier round | Judged | Different texts the judge read | Anchors |
|---|---|---|---|---|---|---|---|
| 1 | 10 | 1,000 | 199 | – | 801 | 601 | – |
| 2 | 12 | 1,200 | 312 | 451 | 437 | 360 | 182 |
| 3 | 10 | 1,000 | 181 | 495 | 324 | 302 | 166 |

Checks:

| Check | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| 2 questions per batch judged again in the next batch: answers with the same label both times | 55 of 57 | 65 of 70 | 42 of 42 |
| Anchors that round 1 called correct: called correct again | – | 130 of 136 | 125 of 131 |
| Anchors that round 1 called something else: same label again | – | 41 of 46 | 32 of 35 |
| Answers that say "not found" in their own words, labelled `no_answer` by the judge | 9 | 9 | 4 |
| Labels picked at random and read again next to the facts, by Claude Opus | 12 of 12 fit | 7 of 8 fit | 7 of 7 fit |

- The labels read again: in round 1, 4 correct, 3 partly, 3 wrong and 2 no_answer. In round 2, the one
  that does not fit is an answer called wrong that gives the first step of a claim (contact support
  by email), so it reads as partly. In round 3, 2 correct, 2 partly, 2 wrong and 1 no_answer; 2 of
  them are close calls.
- Some judges in rounds 2 and 3 wrote their labels file through a short Python script, with the
  labels typed in by hand and a few questions given "all correct" in one line. The two such
  questions read again in round 3 (10 and 7 answers) fit answer by answer.
- No answer to these 100 questions was cut off by the 600-token cap, in any round.
- No check by a person yet.

## Results (100 questions, company filter)

Scores out of 100 (a dash: those answers are not in yet):

| Model, chunks | md | DOCX | PDF, PyMuPDF | PDF, Docling |
|---|---|---|---|---|
| Mistral 24B, plain | 57.0 | 58.0 | 49.0 | 55.0 |
| Mistral 24B, with path | 82.0 | 82.5 | 77.5 | 83.0 |
| Mistral 24B, enriched | 80.5 | 81.0 | 78.0 | 81.5 |
| Qwen2.5-32B, plain | 53.0 | 54.0 | 44.0 | 54.0 |
| Qwen2.5-32B, with path | 78.0 | 78.0 | 70.0 | 77.0 |
| Qwen2.5-32B, enriched | 76.5 | 77.0 | 70.5 | 79.0 |
| Qwen2.5-7B, plain | 50.0 | 51.0 | 41.5 | – |
| Qwen2.5-7B, with path | 75.0 | 76.5 | – | – |
| Qwen2.5-7B, enriched | 77.5 | 77.5 | – | – |
| Qwen3-32B, enriched | 85.5 | – | – | – |

All the labels:

| Answer set | Correct | Partly | Wrong | No answer | Score |
|---|---|---|---|---|---|
| md, Mistral 24B, plain | 53 | 8 | 4 | 35 | 57.0 |
| md, Mistral 24B, with path | 80 | 4 | 4 | 12 | 82.0 |
| md, Mistral 24B, enriched | 76 | 9 | 3 | 12 | 80.5 |
| md, Qwen2.5-32B, plain | 49 | 8 | 4 | 39 | 53.0 |
| md, Qwen2.5-32B, with path | 77 | 2 | 3 | 18 | 78.0 |
| md, Qwen2.5-32B, enriched | 74 | 5 | 3 | 18 | 76.5 |
| md, Qwen2.5-7B, plain | 45 | 10 | 5 | 40 | 50.0 |
| md, Qwen2.5-7B, with path | 69 | 12 | 6 | 13 | 75.0 |
| md, Qwen2.5-7B, enriched | 72 | 11 | 3 | 14 | 77.5 |
| md, Qwen3-32B, enriched | 82 | 7 | 4 | 7 | 85.5 |
| docx, Mistral 24B, plain | 53 | 10 | 3 | 34 | 58.0 |
| docx, Mistral 24B, with path | 80 | 5 | 4 | 11 | 82.5 |
| docx, Mistral 24B, enriched | 76 | 10 | 2 | 12 | 81.0 |
| docx, Qwen2.5-32B, plain | 50 | 8 | 5 | 37 | 54.0 |
| docx, Qwen2.5-32B, with path | 76 | 4 | 3 | 17 | 78.0 |
| docx, Qwen2.5-32B, enriched | 74 | 6 | 3 | 17 | 77.0 |
| docx, Qwen2.5-7B, plain | 46 | 10 | 5 | 39 | 51.0 |
| docx, Qwen2.5-7B, with path | 72 | 9 | 6 | 13 | 76.5 |
| docx, Qwen2.5-7B, enriched | 72 | 11 | 2 | 15 | 77.5 |
| pdf_pymupdf, Mistral 24B, plain | 43 | 12 | 4 | 41 | 49.0 |
| pdf_pymupdf, Mistral 24B, with path | 71 | 13 | 2 | 14 | 77.5 |
| pdf_pymupdf, Mistral 24B, enriched | 69 | 18 | 2 | 11 | 78.0 |
| pdf_pymupdf, Qwen2.5-32B, plain | 39 | 10 | 5 | 46 | 44.0 |
| pdf_pymupdf, Qwen2.5-32B, with path | 64 | 12 | 4 | 20 | 70.0 |
| pdf_pymupdf, Qwen2.5-32B, enriched | 63 | 15 | 5 | 17 | 70.5 |
| pdf_pymupdf, Qwen2.5-7B, plain | 35 | 13 | 10 | 42 | 41.5 |
| pdf_docling, Mistral 24B, plain | 49 | 12 | 2 | 37 | 55.0 |
| pdf_docling, Mistral 24B, with path | 80 | 6 | 2 | 12 | 83.0 |
| pdf_docling, Mistral 24B, enriched | 75 | 13 | 3 | 9 | 81.5 |
| pdf_docling, Qwen2.5-32B, plain | 49 | 10 | 3 | 38 | 54.0 |
| pdf_docling, Qwen2.5-32B, with path | 73 | 8 | 3 | 16 | 77.0 |
| pdf_docling, Qwen2.5-32B, enriched | 76 | 6 | 2 | 16 | 79.0 |

Differences in score (points out of 100, with the 95% interval). The chunk text, in each format:

| Comparison | md | DOCX | PDF, PyMuPDF | PDF, Docling |
|---|---|---|---|---|
| with path minus plain, Mistral 24B | +25.0 (+16.0 to +34.5) | +24.5 (+16.0 to +33.5) | +28.5 (+20.0 to +37.5) | +28.0 (+19.5 to +37.0) |
| with path minus plain, Qwen2.5-32B | +25.0 (+16.0 to +34.5) | +24.0 (+15.0 to +33.5) | +26.0 (+17.5 to +34.5) | +23.0 (+14.5 to +32.0) |
| with path minus plain, Qwen2.5-7B | +25.0 (+16.5 to +34.5) | +25.5 (+16.5 to +35.0) | – | – |
| enriched minus with path, Mistral 24B | -1.5 (-8.0 to +5.5) | -1.5 (-7.5 to +4.5) | +0.5 (-6.5 to +8.0) | -1.5 (-7.0 to +4.5) |
| enriched minus with path, Qwen2.5-32B | -1.5 (-8.0 to +5.0) | -1.0 (-7.0 to +5.0) | +0.5 (-5.5 to +7.0) | +2.0 (-4.0 to +8.5) |
| enriched minus with path, Qwen2.5-7B | +2.5 (-3.0 to +8.0) | +1.0 (-5.5 to +8.0) | – | – |

The formats, for each model:

| Model, chunks | DOCX minus md | PyMuPDF minus md | Docling minus md | Docling minus PyMuPDF |
|---|---|---|---|---|
| Mistral 24B, with path | +0.5 (-1.5 to +2.5) | -4.5 (-8.5 to -1.0) | +1.0 (-2.5 to +5.0) | +5.5 (+1.0 to +10.5) |
| Mistral 24B, enriched | +0.5 (-2.5 to +3.5) | -2.5 (-7.5 to +2.5) | +1.0 (-3.5 to +6.0) | +3.5 (-1.5 to +9.0) |
| Qwen2.5-32B, with path | +0.0 (-2.0 to +2.5) | -8.0 (-13.0 to -4.0) | -1.0 (-4.0 to +2.0) | +7.0 (+2.5 to +12.5) |
| Qwen2.5-32B, enriched | +0.5 (+0.0 to +1.5) | -6.0 (-12.0 to -0.5) | +2.5 (-1.5 to +6.5) | +8.5 (+2.5 to +15.0) |
| Qwen2.5-7B, with path | +1.5 (-2.5 to +6.0) | – | – | – |
| Qwen2.5-7B, enriched | +0.0 (-3.0 to +3.5) | – | – | – |

The models (md, enriched chunks):

| Comparison (md, enriched) | Difference | 95% interval |
|---|---|---|
| Qwen3-32B minus Qwen2.5-32B | +9.0 | +3.0 to +15.5 |
| Qwen2.5-32B minus Qwen2.5-7B | -1.0 | -7.0 to +5.0 |
| Mistral 24B minus Qwen2.5-32B | +4.0 | -1.0 to +9.0 |

The md labels split by whether the right chunk was in the answer's top 5 (from the chunk labels of
the retrieval check). Each cell: correct / partly / wrong / no answer.

| Answer set | Right chunk in top 5 | Labels | Not in top 5 | Labels |
|---|---|---|---|---|
| Mistral 24B, plain | 64 | 50 / 6 / 2 / 6 | 35 | 3 / 1 / 2 / 29 |
| Mistral 24B, with path | 95 | 80 / 4 / 1 / 10 | 5 | 0 / 0 / 3 / 2 |
| Mistral 24B, enriched | 93 | 76 / 7 / 2 / 8 | 7 | 0 / 2 / 1 / 4 |
| Qwen2.5-32B, plain | 64 | 47 / 6 / 2 / 9 | 35 | 2 / 1 / 2 / 30 |
| Qwen2.5-32B, with path | 95 | 77 / 2 / 1 / 15 | 5 | 0 / 0 / 2 / 3 |
| Qwen2.5-32B, enriched | 93 | 74 / 3 / 2 / 14 | 7 | 0 / 2 / 1 / 4 |
| Qwen2.5-7B, plain | 64 | 43 / 8 / 3 / 10 | 35 | 1 / 2 / 2 / 30 |
| Qwen2.5-7B, with path | 95 | 69 / 12 / 3 / 11 | 5 | 0 / 0 / 3 / 2 |
| Qwen2.5-7B, enriched | 93 | 71 / 10 / 2 / 10 | 7 | 1 / 1 / 1 / 4 |
| Qwen3-32B, enriched | 93 | 81 / 6 / 3 / 3 | 7 | 1 / 1 / 1 / 4 |

With plain chunks, 1 question has a chunk the retrieval check never judged, so it is left out of this split.

What it says (the step-by-step view, with the points lost at each step, is in `step_by_step.md`):

- The section path is the big step, in every format: +23 to +28.5 points over plain chunks, for every
  model. On md the answers follow retrieval: with the path, the right chunk is in the top 5 for 95
  questions instead of 64.
- Enriched chunks add nothing more that 100 questions can show, in any format (-1.5 to +2.5; every
  interval holds 0).
- DOCX scores the same as md: 0 to +1.5 points, and every interval holds 0.
- PDF parsed with PyMuPDF loses points: with the path, -4.5 for Mistral 24B and -8.0 for
  Qwen2.5-32B, both intervals below 0; with enriched chunks, -2.5 and -6.0. It is also the lowest
  with plain chunks (49.0, 44.0 and 41.5, against 57.0, 53.0 and 50.0 on md).
- PDF parsed with Docling scores like md (-1.0 to +2.5) and above PyMuPDF (+3.5 to +8.5; 3 of the 4
  intervals are above 0). For PDFs, the parser matters.
- The newer model helps: Qwen3-32B scores 9 points more than Qwen2.5-32B on the same chunks (md,
  enriched). It gives no answer less often (7 against 18) and is wrong about as often (4 against 3),
  so its extra answers are right, not guesses.
- A bigger model of the same family does not: Qwen2.5-7B and Qwen2.5-32B score about the same, on md
  and on DOCX (76.5 against 78.0 with the path, 77.5 against 77.0 enriched).
- Mistral 24B is 4 points above Qwen2.5-32B on md (the interval holds 0), and it is above it in
  every format and with every chunk type, by 1 to 7.5 points.
- Most lost answers are the model giving up, not retrieval: with path or enriched chunks the right
  chunk is in the top 5 for 93 to 95 questions, and the older models still give no answer for 8 to 15
  of them (Qwen3-32B: 3).
- When the right chunk is not in the top 5, the models mostly give no answer (29 or 30 of 35 with
  plain chunks), and give a wrong answer 1 to 3 times.

Notes:

- 100 questions is a sample, so small differences cannot be told apart from luck. The intervals are
  in the tables above and in `scores.json`.
- 41 differences are compared. With 95% intervals, about 2 in 41 can miss 0 by luck alone, so one
  interval just past 0 is weak evidence on its own. The gains from the path are far from 0; the PDF
  gaps are closer.
- The judge compares an answer with the supporting facts only. An answer that gives other true
  details instead of the ones in the facts counts as wrong. For example, for the differences between
  Velvera One and Velvera Edge the facts compare screen, processor and battery, and one answer
  compares software features instead.
- The labels are the judge's answers, so judging again can give slightly different labels.
- The split by right chunk is for md only: the retrieval check labelled md chunks only.
- Not judged yet, because those answers are not in yet: Qwen3-32B's plain and with-path md answers
  and all its DOCX and PDF answers, and Qwen2.5-7B's PyMuPDF with-path and enriched answers and all
  its Docling answers. They go in as round 4, the same way.

## Files

| File | What it is |
|---|---|
| `make_answer_batches.py` | makes one round's batches from the answer files (`make_answer_batches.py N` for round N, 1 to 4) |
| `make_full_batches.py` | makes round 5: the other 971 questions for the first 48 answer sets, with a repeat and an anchor in every batch |
| `judge_prompt.md` | the judge's instructions, the same for every round |
| `score_answers.py` | checks the judge, scores every answer set over rounds 1 to 4 (the first 100 questions), writes `scores.json` |
| `score_seven_models.py` | scores all 84 answer sets (7 models) on all 1,071 questions from rounds 1 to 6, with the extra views; writes `seven_models.json`, and its printed tables are `seven_models_output.txt` |
| `winners_by_category.py` | which of the first 4 models wins each question type, on all 1,071 questions; writes `winners_by_category.json` |
| `extra_analysis.py` | more views of the 48 answer sets on all 1,071 questions (question types, the score when a model does answer, retrieval against answer, the hardest questions, cost against score); writes `extra_analysis.json` |
| `judge_labels.py` | the published label of every answer (84 sets x 1,071 questions, rounds 1 to 6) in one function, `all_labels()`; used by the results site and `../retrieval_vs_answer/score_by_verdict.py` |
| `round1/` to `round6/` | `batch_N.txt` (what the judge read), `labels_N.json` (its labels), `key.json` (which answer set wrote which answer; from round 2 on also the answers that kept an earlier label, and the anchors). Rounds 1 to 4 come from `make_answer_batches.py N`, round 5 from `make_full_batches.py` |
| `scores.json` | the table, the 41 differences with their 95% intervals, the split by right chunk, and the checks |
| `step_by_step.md` | the system step by step: retrieval and score at each step, where the points are lost, and what we observed |

## Run it again

From the project folder, one round at a time (each round needs the labels of the rounds before it):

    python3 experiments/answering/judge_answers/make_answer_batches.py 1
    # judge: one Claude Sonnet agent per batch, with judge_prompt.md, writes round1/labels_N.json
    python3 experiments/answering/judge_answers/make_answer_batches.py 2
    # judge round 2 the same way
    python3 experiments/answering/judge_answers/make_answer_batches.py 3
    # judge round 3 the same way
    python3 experiments/answering/judge_answers/score_answers.py

The batch files come out the same every time (fixed seeds). To add new answer sets, put them in a
new round in `ROUND_SETS` (with a seed in `SEEDS`) in `make_answer_batches.py`, and add the round
number to `ROUNDS` in `score_answers.py`.
