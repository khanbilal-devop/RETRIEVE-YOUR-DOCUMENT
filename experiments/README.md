# Experiments

Each folder here answers one question about the system and keeps everything needed to check the
answer: the script that made the test, the judge's instructions, the batches it read, its labels,
and the script that turns labels into numbers. Every scoring script runs on a laptop in seconds and
gives back the committed results exactly, and every batch maker gives back the committed batches
(`tests/experiments/` checks both, and that each script stops with a clear message on broken input).

Most labels come from an LLM judge (Claude Sonnet, one Claude Code agent per batch). No person
checked them. Differences are quoted with a 95% interval (bootstrap over questions); a difference
whose interval holds 0 is a tie.

| Folder | Question | Result (details in the folder's README) |
|---|---|---|
| [enrichment/](enrichment/README.md) | Which model should enrich the chunks? | 4 models on 50 chunks: Qwen2.5-32B 94.2, Mistral-24B 91.6, Qwen3-32B 91.0, Qwen2.5-7B 81.5; Qwen2.5-32B chosen |
| [retrieval/compare_with_authors/](retrieval/compare_with_authors/README.md) | Is our retrieval as good as the benchmark authors'? | 100 questions, one judge for all: with the heading path we match their GPT-4.1 chunks (top 5 has a useful chunk 95 vs 96) |
| [retrieval/completeness/](retrieval/completeness/README.md) | Do the top 5 chunks hold the whole answer? | All 1,071 questions: plain about 42% complete, with path about 74%, enriched about 74% |
| [answering/judge_answers/](answering/judge_answers/README.md) | Which choice changes the answers most: source, chunk type or model? | 84 answer sets × 1,071 questions: chunk type dominates (path − plain about +25); the four Qwen3 models tie at about 78 |
| [answering/retrieval_vs_answer/](answering/retrieval_vs_answer/README.md) | How does retrieval quality map to the answers? | All 84 sets: with every fact retrieved, all three chunk types score about 94 (partial 62 to 72, missing 11 to 16); with path and enriched win because their top 5 is complete for about 74% of questions against 42%; on the same complete chunks Qwen3-8B beats Qwen2.5-7B by 7.2 |

## Re-running the numbers

From the repo root, with the project's Python:

```bash
python experiments/enrichment/evaluation/score_rules.py            # rule scores of the 4 enrichment models
python experiments/enrichment/evaluation/final_score.py            # 70% reading + 30% rules
python experiments/retrieval/compare_with_authors/score.py         # our retrieval vs the authors'
python experiments/retrieval/completeness/tally.py md_plain        # one source and chunk type (12 in all)
python experiments/answering/judge_answers/score_answers.py        # rounds 1 to 4 (100 questions)
python experiments/answering/judge_answers/score_seven_models.py   # all 7 models, all 1,071 questions
python experiments/answering/judge_answers/winners_by_category.py  # which model wins each question type
python experiments/answering/judge_answers/extra_analysis.py       # cost against score, refusals, retrieval
python experiments/answering/retrieval_vs_answer/score_by_verdict.py  # answers by retrieval verdict (all 84 sets)
```

Each writes its `*.json` next to itself. The pipeline command (`python -m src.pipeline`, layer 9)
runs all 20 of them on a copy of this folder and checks each gives back its committed file. The batch-making scripts (`make_*batches.py`) rebuild the
judge's input; they give the same batches every time (fixed seeds). Do not edit the `round*/labels_*.json`
files: they are the evidence behind the README tables.
