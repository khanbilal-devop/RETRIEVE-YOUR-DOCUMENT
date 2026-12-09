# Findings

## Chunk

### 1. One vector database can hold many companies without mixing their answers

A company tag on every chunk and on every question keeps retrieval inside the right company.

| | Wrong-company chunks in the top 5 |
|---|---|
| With the tag, all 12 runs (4 document types × 3 chunk types) | 0 of 5,355 per run |
| Without the tag (Markdown) | 15 to 30 of 1,071 questions (1.4 to 2.8%) |

Future work: tag the question without being given the company, with a classifier or from the source (for example the user's login).

### 2. With plain chunks, the top 5 often miss part or all of the answer

All 1,071 questions, judged against the benchmark's supporting facts.

| Source | Top 5 hold the full answer | Hold part of it | Hold none of it |
|---|---|---|---|
| Markdown | 453 (42.3%) | 259 (24.2%) | 359 (33.5%) |
| DOCX | 468 (43.7%) | 266 (24.8%) | 337 (31.5%) |
| PDF, PyMuPDF | 418 (39.0%) | 270 (25.2%) | 383 (35.8%) |
| PDF, Docling | 444 (41.5%) | 271 (25.3%) | 356 (33.2%) |

Questions that need more than one fact do worst: 44 to 50% complete with 1 fact, about 20% with 2.
