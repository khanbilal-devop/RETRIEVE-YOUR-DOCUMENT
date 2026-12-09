# Findings

## Chunk

### 1. One vector database can hold many companies without mixing their answers

A company tag on every chunk and on every question keeps retrieval inside the right company.

| | Wrong-company chunks in the top 5 |
|---|---|
| With the tag, all 12 runs (4 document types × 3 chunk types) | 0 of 5,355 per run |
| Without the tag (Markdown) | 15 to 30 of 1,071 questions (1.4 to 2.8%) |

Future work: tag the question without being given the company, with a classifier or from the source (for example the user's login).
