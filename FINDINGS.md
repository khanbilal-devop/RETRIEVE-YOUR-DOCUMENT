# Findings

## Chunk

### 1. One vector database can hold many companies without mixing their answers

A company tag on every chunk and on every question keeps retrieval inside the right company.

| | Wrong-company chunks in the top 5 |
|---|---|
| With the tag, all 12 runs (4 document types × 3 chunk types) | 0 of 5,355 per run |
| Without the tag (Markdown) | 15 to 30 of 1,071 questions (1.4 to 2.8%) |

Future work: tag the question without being given the company, with a classifier or from the source (for example the user's login).

### 2. With plain chunks, the top 5 often miss part or all of the answer (Markdown)

All 1,071 questions, judged against the benchmark's supporting facts.

| Top 5 chunks | Questions |
|---|---|
| Hold the full answer | 453 (42.3%) |
| Hold part of it | 259 (24.2%) |
| Hold none of it | 359 (33.5%) |

Questions that need more than one fact do worst: 48% complete with 1 fact, 21% with 2.
