# How does retrieval quality map to the answers?

For every answer of the 84 answer sets (1,071 questions each, 89,964 answers): did its top 5 chunks
hold every fact, part of them or none, and how did the judge label the answer? Each answer gets the
verdict of the retrieval it was written from (`../../retrieval/completeness/`, 12 runs: 4 sources x
3 chunk types) and the label the judge gave it (`../judge_answers/`, rounds 1 to 6). Done on
16 December 2026.

- `score_by_verdict.py` joins the two and writes `results.json`. It runs in a few seconds and gives the
  same file every time (bootstrap with a fixed seed, 1,000 draws); `tests/experiments/` checks this.
- The labels come through `../judge_answers/judge_labels.py`, the same loader the results site uses.
- Scores are out of 100 (correct + half of partly). Intervals are 95% bootstrap intervals over the questions.
- The results site shows `results.json` on its Chunk types and Beyond retrieval pages.

## Results

The answer score for each retrieval verdict (7 models and 4 sources together), with the share of
questions that got that verdict:

| Chunk type | Complete | Partial | Missing |
|---|---|---|---|
| Plain | 41.6% of questions, 94.0 (92.6 to 95.3) | 24.9%, 62.5 (58.5 to 66.1) | 33.5%, 11.3 (9.3 to 13.6) |
| With path | 73.9%, 94.1 (93.1 to 95.0) | 19.4%, 70.5 (66.7 to 74.3) | 6.7%, 15.1 (9.7 to 20.7) |
| Enriched | 73.3%, 93.8 (92.7 to 94.7) | 20.7%, 71.7 (68.0 to 75.4) | 6.0%, 15.5 (9.6 to 22.2) |

- With every fact retrieved, the three chunk types score the same (about 94). With-path and enriched
  chunks score higher overall because their top 5 is complete far more often (about 74% of the
  questions against 42%).
- When retrieval missed, most answers said they could not find the answer (no_answer: plain 64.8%,
  with path 43.7%, enriched 37.6%), and many of the rest were wrong (19.4%, 34.8%, 39.9%).

Each model, on complete retrieval only:

| Model | Score |
|---|---|
| Qwen3-32B-FP8 | 95.9 (94.9 to 96.9) |
| Qwen3-32B | 95.7 (94.6 to 96.6) |
| Qwen3-30B-A3B | 95.3 (94.4 to 96.2) |
| Mistral 24B | 95.1 (93.9 to 96.2) |
| Qwen3-8B | 94.9 (93.8 to 95.8) |
| Qwen2.5-32B | 93.1 (91.7 to 94.3) |
| Qwen2.5-7B | 87.7 (86.2 to 89.3) |

Two models on the very same complete chunks (8,088 answer pairs each), so the difference is the model:

| Pair | What differs | Difference |
|---|---|---|
| Qwen3-8B − Qwen2.5-7B | newer generation, same size | +7.2 (5.8 to 8.5) |
| Qwen3-32B − Qwen2.5-32B | newer generation, same size | +2.6 (1.7 to 3.5) |
| Qwen3-32B − Qwen3-8B | 4 times bigger, same generation | +0.8 (0.1 to 1.5) |

By question type, on complete retrieval, Comparative (88.6, 85.9 to 90.8) and Temporal (75.0, 60.2 to
88.2; only 28 questions) stay the hardest; the other types score 92.5 to 97.2.

`results.json` also holds three worked examples (q0151, q0171, q0190): questions where every model read
complete chunks and the answers still differ, with the chunks and all 7 answers.

Both the completeness verdicts and the answer labels come from an LLM judge (Claude Sonnet). No person
checked them.

An earlier, smaller check (the first 100 questions, Markdown only: did the right chunk reach the top 5?)
is the `retrieval` part of `../judge_answers/seven_models.json` and `../judge_answers/extra_analysis.json`.

## Files

| File | What it is |
|---|---|
| `score_by_verdict.py` | joins every answer with its retrieval verdict and works out the scores; writes `results.json` |
| `results.json` | `chunks` (for each chunk type: each verdict's share of questions, answers, score, interval and label shares, and each model's score per verdict), `complete_by_model`, `model_by_verdict`, `complete_answers`, `all_answers`, `same_chunk_gaps`, `complete_by_type` and `examples` |

## Run it again

From the project folder:

    python experiments/answering/retrieval_vs_answer/score_by_verdict.py
