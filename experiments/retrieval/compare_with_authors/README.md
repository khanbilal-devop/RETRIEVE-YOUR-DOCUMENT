# Our retrieval next to the benchmark authors' retrieval

The benchmark (RAG-Multi-Corpus) comes with the authors' own retrieval results for two runs,
"normal" chunks and "fewer-token" chunks. Both were cut by GPT-4.1, searched with BGE-M3 and
judged by GPT-4.1. We wanted to know if our chunks do better or worse. Their labels cannot score
our chunks, so we judged both sides again with one judge. Done on 7 December 2026.

## How

1. Pick 100 questions: 25 for each of the 4 companies the authors cover (fixed seed).
2. Round 1: for each question, the judge (Claude Sonnet) reads the expected passages and every chunk
   our 4 systems put in their top 5, shuffled and renamed c1, c2, ... It marks each chunk true or
   false: does it hold at least one expected passage, all of it or a substantial part?
   The exact instructions are in `judge_prompt.md`.
3. Round 2: the same judge and the same instructions, on the authors' top 5 of both runs. Their
   results file keeps only the first 200 characters of each chunk, so the full chunks are read
   from the dataset's own git history (folders `parsed-chunks` and `parsed-chunks-less-tokens`).
4. Score everyone with the authors' four measures at k = 5 (`metrics.py`, the same formulas as theirs).

Checks that the judge is fair:

- In each round, 2 questions per batch are judged twice. Same label both times on all 92 chunks
  (round 1) and all 98 chunks (round 2).
- 200 of our chunks from round 1 were mixed into round 2. 196 of them kept their label.
- In the authors' fewer-token run, 203 of the 500 top-5 results are a copy of a chunk higher in the
  same list (same document, same text). A copy counts as not relevant, so one chunk cannot count
  twice. Our systems have no copies.

## Results (100 questions, top 5, one judge for all)

| System | Top 5 has a useful chunk | Recall | Precision | MRR | NDCG |
|---|---|---|---|---|---|
| Authors, normal chunks | 96 | 0.882 | 0.264 | 0.809 | 0.847 |
| Authors, fewer-token chunks | 83 | 0.740 | 0.212 | 0.728 | 0.744 |
| Ours, plain | 64 | 0.568 | 0.154 | 0.480 | 0.521 |
| Ours, with path | 95 | 0.883 | 0.274 | 0.811 | 0.845 |
| Ours, enriched (reranked) | 94 | 0.878 | 0.272 | 0.841 | 0.863 |
| Ours, enriched + company filter | 93 | 0.868 | 0.270 | 0.831 | 0.853 |

What it says:

- Our with-path and enriched chunks tie the authors' normal chunks. Every difference is below 0.04,
  and its 95% interval holds 0.
- They beat the authors' fewer-token chunks on every measure (recall +0.14, MRR +0.08 to +0.11).
- The section path is the big step for us (recall +0.32 over plain). Enriched adds nothing more
  that 100 questions can show.
- With their own judge the authors' scores look higher: GPT-4.1 called 46% of their chunks relevant,
  our judge 30%. That is why everyone is judged by one judge here.

Notes:

- The authors' chunks are bigger than ours: about 113 words (normal) and 97 words (fewer-token),
  against 62 to 72 words for ours.
- The authors' search has no company filter, like our systems without the filter.
- 100 questions is a sample, so small differences cannot be told apart from luck.
  The 95% intervals of the differences are in `scores.json`.

## Files

| File | What it is |
|---|---|
| `make_judge_batches.py` | makes the judge's batches for round 1 and round 2 |
| `judge_prompt.md` | the judge's instructions (the same in both rounds) |
| `metrics.py` | the authors' four measures |
| `score.py` | checks the judge, scores every system, writes `scores.json` |
| `round1/`, `round2/` | `batch_N.txt` (what the judge read), `labels_N.json` (its answers), `key.json` (which chunk is which) |
| `scores.json` | the table, the differences with their 95% intervals, and the checks |

## Run it again

From the project folder:

    python3 experiments/retrieval/compare_with_authors/make_judge_batches.py 1
    # judge round 1: one Claude Sonnet agent per batch, with judge_prompt.md, writes round1/labels_N.json
    python3 experiments/retrieval/compare_with_authors/make_judge_batches.py 2
    # judge round 2 the same way
    python3 experiments/retrieval/compare_with_authors/score.py

The batch files come out the same every time (fixed seeds). The labels are the judge's answers,
so judging again can give slightly different labels.

**Inputs.** Three of our four systems are the older runs without the company filter. Those files were
removed from the repo to keep only the runs the answers use (now in `output/retrieval/`); the judge labels and scores here
are unchanged. To re-make the batches, restore them first:
`git checkout 581fda5 -- data/retrieval/no_company_filter`.
