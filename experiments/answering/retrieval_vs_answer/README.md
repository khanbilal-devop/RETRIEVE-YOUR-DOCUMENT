# Retrieval quality versus answer behaviour (planned, not done)

**Status: not done.** This folder held the brief for a later analysis. The analysis was never run,
and no result in the repo comes from it.

## The question

For each question we know (a) whether the top 5 chunks held the full answer, part of it or none of
it (`experiments/retrieval/completeness/`), and (b) how the judge labelled each model's answer
(`experiments/answering/judge_answers/`). Joining the two would show:

- when retrieval is complete, how often a model still says "could not find" or answers wrongly;
- when retrieval is partial, whether a model answers the part it has, refuses, or answers in full
  anyway (overreach);
- when retrieval is missing, whether a model refuses or invents an answer.

## What exists instead

A smaller version of this check, on the **first 100 questions and the Markdown chunks only**, uses
the retrieval comparison's chunk labels (did the right chunk reach the top 5?):

- `experiments/answering/judge_answers/score_seven_models.py`, section "When the right chunk was not
  retrieved" (output: `"retrieval"` in `seven_models.json`);
- `experiments/answering/judge_answers/extra_analysis.py` (output: `"retrieval"` in
  `extra_analysis.json`), which also reports the share of lost points that come from a missed chunk.

## The data a full analysis would use

- Retrieval completeness per question, all 1,071 questions: `experiments/retrieval/completeness/<source>_<plain|path|enriched>/results.json`
  (`complete`, `partial` or `missing`; rule in `tally.py`).
- Answer labels per question, all 84 answer sets: `experiments/answering/judge_answers/round1` to
  `round6`, joined in memory by `score_seven_models.py` (`by_set`: answer set → question → label).
- The answer files the labels belong to: `output/answers/<format>/<model>/<collection>_answers.json`.

Both label sets come from an LLM judge (Claude Sonnet); no person checked them.
