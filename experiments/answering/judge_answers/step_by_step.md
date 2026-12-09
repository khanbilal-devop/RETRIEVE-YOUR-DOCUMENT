# The system step by step

How the RAG system got better, one change at a time, on the 100 questions of the scoring (md
answers, company filter). The numbers come from `scores.json` (made by `score_answers.py`),
except the one marked ¹.

## The steps

| Step | What changed | Right chunk in the top 5 (of 100 questions) | Score (of 100) | Change in score | 95% interval of the change |
|---|---|---|---|---|---|
| 1 | Plain chunks, answers by Mistral 24B | 64 | 57.0 | – | – |
| 2 | + the section path in each chunk | 95 | 82.0 | +25.0 | +16.0 to +34.5 |
| 3 | + enriched chunks (summary and questions), reranked | 93 | 80.5 | -1.5 | -8.0 to +5.5 |
| 4 | Qwen3-32B instead of Mistral 24B, same chunks as step 3 | 93 | 85.5 | +5.0 | 0.0 to +10.5 ¹ |

¹ Not in `scores.json` yet. It was computed with the same bootstrap as `score_answers.py`
(4,000 draws over the questions, seed 7).

For comparison, the benchmark authors' best retrieval has the right chunk in the top 5 for 96 of
these 100 questions (`experiments/retrieval/compare_with_authors`).

```mermaid
xychart-beta
    title "Questions with the right chunk in the top 5"
    x-axis ["1. Plain", "2. + path", "3. + enriched", "4. + Qwen3-32B"]
    y-axis "Questions (of 100)" 0 --> 100
    bar [64, 95, 93, 93]
```

```mermaid
xychart-beta
    title "Answer score"
    x-axis ["1. Plain", "2. + path", "3. + enriched", "4. + Qwen3-32B"]
    y-axis "Score (of 100)" 0 --> 100
    bar [57, 82, 80.5, 85.5]
```

Steps 1 to 3 use Mistral 24B, the best of the three older models. Qwen2.5-32B and Qwen2.5-7B go
through the same steps (53, 78, 76.5 and 50, 75, 77.5): a big jump with the path, then flat.

## Where the points are lost

At each step the questions split in two: the right chunk reached the model (it was in the top 5),
or it did not. Points lost in the first group are lost by the model, since the answer was in front
of it. Points lost in the second group are lost by retrieval. (Each is the number of questions in
the group minus the score in it, from `by_right_chunk_in_top5` in `scores.json`.)

| Step | Score | Lost by the model (right chunk in the top 5) | Lost by retrieval (right chunk not in the top 5) |
|---|---|---|---|
| 1. Plain chunks | 57.0 | 11.0, on 64 questions | 31.5, on 35 questions |
| 2. + section path | 82.0 | 13.0, on 95 questions | 5.0, on 5 questions |
| 3. + enriched, reranked | 80.5 | 13.5, on 93 questions | 6.0, on 7 questions |
| 4. + Qwen3-32B | 85.5 | 9.0, on 93 questions | 5.5, on 7 questions |

In step 1, one more question has a chunk the retrieval check never judged (0.5 points lost there).

The points each model loses with the right chunk in the top 5, and how many of those questions it
answered with "could not find":

| Model | With path | Enriched |
|---|---|---|
| Mistral 24B | 13.0 (10 times) | 13.5 (8 times) |
| Qwen2.5-32B | 17.0 (15 times) | 17.5 (14 times) |
| Qwen2.5-7B | 20.0 (11 times) | 17.0 (10 times) |
| Qwen3-32B | – | 9.0 (3 times) |

## What we observed

1. **The section path is the big win.** With each chunk's section path (its chain of headings) in
   the chunk text, the right chunk is in the top 5 for 95 questions instead of 64, and the score
   goes from 57 to 82. Every model and every format shows the same jump: +23 to +28.5 points.
2. **Enriching and reranking add nothing.** Retrieval stays at 93 (not above 95) and the score at
   80.5 (-1.5). Over all models and formats it is -1.5 to +2.5, never more than luck, and it costs
   an LLM pass over every chunk plus a reranker.
3. **After the path, the model loses the points.** With the path, retrieval loses 5 points (the 5
   questions it misses). The model loses 13 to 20 on the 95 questions where the answer was in front
   of it, mostly by saying "could not find". Its loss looks a little bigger in step 2 than in step 1
   only because 95 questions reach it instead of 64.
4. **A newer model helps; a bigger one does not.** Qwen2.5-7B and Qwen2.5-32B score the same (-1.0,
   interval -7.0 to +5.0). Qwen3-32B, a newer model of the same size as Qwen2.5-32B, scores 9 more
   (+3.0 to +15.5) and loses only 9 points with the right chunk there: 3 "could not find" instead
   of 14. Against Mistral 24B it is +5.0, right at the edge of luck (0.0 to +10.5).
5. **The answers get better without more guessing.** Wrong answers stay at 3 or 4 of 100 at every
   step; every gain comes from fewer "could not find" answers. When retrieval misses, the models
   mostly say "could not find" (29 or 30 of 35 with plain chunks) instead of making something up.
6. **The format matters only through the PDF parser.** DOCX scores the same as md (0 to +1.5).
   PDF parsed with Docling scores like md (-1.0 to +2.5); parsed with PyMuPDF it loses 4.5 to 8
   points with the path. See the README for every format.
7. **Our retrieval is at the authors' level.** With the path, the right chunk is in the top 5 for
   95 questions; the authors' best run has 96.

## What it means

- To score higher, change the model, not the chunks. Chunk work can win back about 5 points at
  most (the questions retrieval misses); the model loses 9 to 20.
- The next run to score: Qwen3-32B on the with-path chunks. That is the simpler pipeline (no
  enrichment pass, no reranker). If Qwen3-32B scores there about what it scores on the enriched
  chunks, path chunks with Qwen3-32B is the final system.

## Notes

- 100 questions is a sample, so small differences cannot be told apart from luck. With 41
  comparisons in the README, about 2 can look real by luck alone.
- The judge compares an answer with the benchmark's supporting facts only, and no person has
  checked the labels yet (see the README).
