# Answering experiments

| Folder | What it is |
|---|---|
| [`judge_answers/`](judge_answers/README.md) | the judge of the 84 answer sets: prompts, batches, labels (rounds 1 to 6), scoring scripts and results. This is where the answering numbers in the main README come from. Start with its README, then `step_by_step.md`. |
| [`retrieval_vs_answer/`](retrieval_vs_answer/README.md) | how complete retrieval maps to the answer labels, for all 84 answer sets: `score_by_verdict.py` writes `results.json`, which the results site shows on its Chunk types and Beyond retrieval pages. |

The answers themselves are in `output/answers/<format>/<model>/`, made by `src/answering/run_answer.py`
(see `src/answering/docs/answering.md`).

The first answer runs (5 to 6 December 2026, before the company filter) were removed on 16 December
2026, as no result used them. They are still in the git history, for example
`git show 0c0b651:experiments/answering/first_runs/README.md`.
