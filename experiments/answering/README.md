# Answering experiments

| Folder | What it is |
|---|---|
| [`judge_answers/`](judge_answers/README.md) | the judge of the 84 answer sets: prompts, batches, labels (rounds 1 to 6), scoring scripts and results. This is where the answering numbers in the main README come from. Start with its README, then `step_by_step.md`. |
| [`first_runs/`](first_runs/README.md) | the first answer runs (5 to 6 December 2026), before the company filter. Kept as history; no result uses them. |
| [`retrieval_vs_answer/`](retrieval_vs_answer/README.md) | a planned analysis (retrieval completeness against answer labels) that was not done. |

The answers themselves are in `output/answers/<format>/<model>/`, made by `src/answering/run_answer.py`
(see `src/answering/docs/answering.md`).
