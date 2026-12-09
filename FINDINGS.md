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

### 3. With enriched chunks, the top 5 hold the full answer for about 3 in 4 questions

All 1,071 questions, judged against the benchmark's supporting facts, with the reranked top 5 of the enriched chunks (company filter on). The judge read the original chunk text only, not the summary or keywords.

| Source | Top 5 hold the full answer | Hold part of it | Hold none of it |
|---|---|---|---|
| Markdown | 792 (73.9%) | 219 (20.4%) | 60 (5.6%) |
| DOCX | 803 (75.0%) | 209 (19.5%) | 59 (5.5%) |
| PDF, PyMuPDF | 760 (71.0%) | 242 (22.6%) | 69 (6.4%) |
| PDF, Docling | 786 (73.4%) | 217 (20.3%) | 68 (6.3%) |

The judge gave the same verdict when 106 questions were judged a second time: 102 to 104 of 106 per source. Labels and counts are in `experiments/retrieval/completeness/<source>_enriched/`. The judge is an LLM and no person has checked its labels.

### 4. With the path added to each chunk, the top 5 hold the full answer for about 74% of questions

Same 1,071 questions and judge as finding 2, but the chunks carry their section path (the form the answering model sees).

| Source | Top 5 hold the full answer | Hold part of it | Hold none of it |
|---|---|---|---|
| Markdown | 799 (74.6%) | 203 (19.0%) | 69 (6.4%) |
| DOCX | 795 (74.2%) | 205 (19.1%) | 71 (6.6%) |
| PDF, PyMuPDF | 784 (73.2%) | 215 (20.1%) | 72 (6.7%) |
| PDF, Docling | 786 (73.4%) | 209 (19.5%) | 76 (7.1%) |

The path adds 30 to 34 points over plain chunks, and the four sources now sit within 1.4 points of each other. Multi-fact questions still do worst: about 80% complete with 1 fact, 52 to 54% with 2.

Caveat: this run used a cheaper judge setup than finding 2 (low effort, passages with 80% word overlap counted as full without the judge, no repeated questions) and was not calibrated against it.
