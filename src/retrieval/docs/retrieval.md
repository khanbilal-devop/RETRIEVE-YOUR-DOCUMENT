# Layer 7: retrieval

Retrieval finds, for every benchmark question, the chunks most likely to hold its answer. The
answering layer (8) then gives the model only the question and these chunks. Each chunk type is
searched its own way, so the experiment can compare them, but every run ends the same: **5 chunks
per question**, saved in one file of the same shape.

- **Input:** the 1,071 benchmark questions (`input/datasets/evaluation_queries.csv`) and the 12
  collections built by layer 6 (Chroma and Qdrant, in `output/indexes/`).
- **Output:** `output/retrieval/<md|docx|pymupdf|docling>/`, one file per chunk type (section 4).
- **Models:** BGE-M3 for the question vectors (the same model that made the chunk vectors), BM25
  for the keyword search, and the reranker `BAAI/bge-reranker-v2-m3`. All three are in
  `libraries/embedding_models/`; BGE-M3 and the reranker are pinned to one commit of their
  repository (`MODEL_REVISION`, `RERANKER_REVISION`), so every run uses the same weights.
- **Settings from the environment:** `CHROMA_HOST`, `CHROMA_PORT` and `QDRANT_URL` (where the stores
  run; default `localhost:8000` and `http://localhost:6333`), and `QUESTION_LIMIT` (search only the
  first N questions; the pipeline sets it for a short run).
- **Run:** start the server the chunk type needs, then run that chunk type's module (section 6).

---

## 1. Where it sits in the project

```
output/indexes/ (Chroma, Qdrant)  ──7 retrieve──▶  output/retrieval/  ──8 answer──▶  output/answers/
```

```
src/retrieval/
  common.py                 shared by every chunk type: read the questions, the company name fix,
                            the Chroma search, where each file is saved (retrieval_file), the collection check
  plain/retrieve_top5.py    plain chunks: Chroma search, top 5
  with_path/retrieve_top5.py  with-path chunks: Chroma search, top 5
  enriched/retrieve_top50.py  enriched chunks, step 1: three Qdrant searches merged with RRF, top 50
  enriched/rerank_top5.py     enriched chunks, step 2: the reranker picks the best 5 of the 50
  docs/                     this file
tests/retrieval/
  test_chroma_retrieval.py    the plain and with-path entry points, the collection check, where files are saved
  test_enriched_retrieval.py  the RRF merge, what is saved per chunk, the reranker's file names
  test_retrieval_runs.py      full runs of every step with in-memory Chroma and Qdrant and stand-in models,
                              plus every way a run can stop (questions file, server, collection, top-50 file, scores)
output/retrieval/
  md/  docx/  pymupdf/  docling/      each: plain_chunks_top5.json, chunks_with_path_top5.json,
                                      enriched_chunks_top50.json, enriched_chunks_reranked_top5.json
```

## 2. The questions and the company filter

`read_questions()` reads the question file and gives each question an id (`q0001` ...), its
company, its type, the question and its **supporting facts** (the passages the benchmark expects).
The supporting facts are saved for scoring later; the answer model never sees them. A question that
appears twice for the same company is kept once.

**Company filter.** Every question belongs to one of the 5 companies, and the benchmark says which.
So every search compares the question only with that company's chunks. This stops a chunk from a
different company that happens to use the same words from taking a place in the top 5. One company
is spelled differently in the question file and in the chunks (`Cloudway 24` vs `CloudWay-24`);
`CHUNK_COMPANY` fixes that before searching.

## 3. How each chunk type is searched

| Chunk type | Store | Steps | Chunks kept |
|---|---|---|---|
| Plain | Chroma | one vector search | 5 |
| With path | Chroma | one vector search | 5 |
| Enriched | Qdrant | three searches → RRF merge (50) → reranker | 5 |

**Plain and with path** (`common.retrieve_chroma_top5`):
1. Turn every question into a vector with BGE-M3 (scaled to length 1).
2. For each question, ask the Chroma collection for the 5 closest chunks of the question's company
   (cosine distance).
3. Save each chunk with its rank, distance, company, doc_key, path, location and text.

The two types use the same code. Only the collection differs: the with-path vectors were made from
"heading path + text", so the heading path takes part in the match.

**Enriched, step 1** (`enriched/retrieve_top50.py`):
1. Make each question's BGE-M3 vector and its BM25 keyword vector.
2. Run three searches in the Qdrant collection, each inside the question's company, each keeping
   its top 100:
   - `text`: the question vector against the chunk text vectors;
   - `summary_questions`: the question vector against the summary + questions vectors;
   - `keywords`: the BM25 vector against the keywords and related words.
3. Merge the three lists with **Reciprocal Rank Fusion**: a chunk gets `1 / (60 + rank)` points from
   each list it is in, and the points are added. A chunk found by two or three searches rises.
4. Save the best 50, each with its RRF points and `found_in` (which search found it, at which rank).

Before searching, it adds an index on the `company` field of the collection, so the filter is fast.

**Enriched, step 2** (`enriched/rerank_top5.py`):
1. Read the top 50 of each question.
2. The reranker reads the question together with each chunk ("path + text") and gives a relevance
   score. Unlike the vector search, it reads both at once, so it can judge them more closely.
3. Keep the 5 with the highest scores. Each keeps `rrf_position` (where the merge had put it) and
   gets `rerank_score` and its new `rank`.

It saves its work every 50 questions in a `.partial.json` file. If it stops, run it again and it
continues where it was; the partial file is removed when the run ends. It stops if a score is not a
number. It runs on the Mac's GPU (`mps`) if there is one.

## 4. The output files

Each source folder (`md`, `docx`, `pymupdf`, `docling`) holds four files, each covering all 1,071 questions:

| File | Made by | Chunks per question | Used by |
|---|---|---|---|
| `plain_chunks_top5.json` | `plain/retrieve_top5.py` | 5 | answering (plain) |
| `chunks_with_path_top5.json` | `with_path/retrieve_top5.py` | 5 | answering (with path) |
| `enriched_chunks_top50.json` | `enriched/retrieve_top50.py` | 50 | the reranker only |
| `enriched_chunks_reranked_top5.json` | `enriched/rerank_top5.py` | 5 | answering (enriched) |

The collection name sets the folder: `plain_chunks_docx` goes to `docx/plain_chunks_top5.json`, and
the Markdown collection, which has no ending, goes to `md/`. `retrieval_file()` in `common.py` is
the one place that builds these paths; the top folder comes from `retrieval_dir` in `default.yaml`.

Every file has this shape:

```
{"collection": "...", "top_k": 5, "questions": [
  {"id": "q0001", "company": "...", "type": "...", "question": "...", "supporting_facts": [...],
   "retrieved": [{"rank": 1, "chunk_id": "...", "company": "...", "doc_key": "...", "path": "...",
                  "first_line": 4, "last_line": 9, "text": "...", ...}]}]}
```

- Where a chunk sits: `first_line`/`last_line` (Markdown), `first_page`/`last_page` (PDF) or
  `first_position`/`last_position` (DOCX).
- Plain and with path add `distance`. Enriched adds `rrf_points` and `found_in`; the reranked file
  also adds `rerank_score` and `rrf_position`.
- The `collection` field inside the committed files still has the run names they were made with,
  for example `plain_chunks_filtered` and `enriched_chunks_docx_filtered_reranked`. The answer files
  use the same names. A new run writes the plain collection name.

## 5. Checks and errors

Every stop prints `error: ...` with what is wrong and how to fix it; none ends in a raw traceback.

- **Collection name:** every module accepts only its own chunk type's collections. A wrong name,
  such as `chunks_with_path_docx` given to `plain`, stops before any search and lists the allowed names.
- **Question file:** a missing file, a row without 4 columns, supporting facts that are not JSON,
  or a file with no questions stops the run, naming the file and the line.
- **Server and collection:** a server that is not running, or a collection that is not there, stops
  the run with the command to start or build it. This is checked before the models load.
- **Fewer chunks than asked:** if a company has fewer than 5 chunks, the question gets what there
  is, and the run prints how many questions were short.
- **Reranker input:** a missing top-50 file says to run `retrieve_top50` first; a file that is not
  JSON, has no questions, or has a question with no chunks is named with its fault.
- **Reranker scores:** a score that is not a number stops the run; work saved in the partial file is kept.

**Re-running.** The reranker continues where it stopped. The other three modules search everything
again and **overwrite** their file in `output/retrieval/`. Those files are the inputs of the
published answers, so do not re-run them unless a new run is meant (AGENTS.md, rule 6).

## 6. Running it

```bash
chroma run --path output/indexes/chroma_db --port 8000            # for plain and with path
docker start qdrant                                               # for enriched

python -m src.retrieval.plain.retrieve_top5                       # plain_chunks         -> md/plain_chunks_top5.json
python -m src.retrieval.with_path.retrieve_top5 chunks_with_path_docx  # another source   -> docx/chunks_with_path_top5.json
python -m src.retrieval.enriched.retrieve_top50 enriched_chunks_pymupdf  # step 1         -> pymupdf/enriched_chunks_top50.json
python -m src.retrieval.enriched.rerank_top5 enriched_chunks_pymupdf     # step 2         -> pymupdf/enriched_chunks_reranked_top5.json
```

With no name, each module searches its Markdown collection.

## 7. How good is it

Two experiments check the retrieval itself, both judged by an LLM that no person checked:

- `experiments/retrieval/completeness/`: for all 1,071 questions, do the 5 chunks hold everything
  the supporting facts say a complete answer needs? Results per source and chunk type are in its README.
- `experiments/retrieval/compare_with_authors/`: our retrieval next to the benchmark authors' on
  100 questions, scored with their four measures, with 95% intervals in `scores.json`.

## 8. Tests

`pytest tests/retrieval` (51 tests) needs no server and no model. Chroma and Qdrant are swapped for
their in-memory versions with a few made-up chunks, BGE-M3 for a stand-in that gives each question a
chosen vector, BM25 for a word counter, and the reranker for a stand-in score. They cover:

- reading the questions (ids, repeats, the file's BOM) and each broken question file;
- the Chroma search: the 5 closest chunks, only the question's company, the company name fix, a
  company with fewer than 5 chunks, a missing collection or server;
- the enriched search: the RRF merge of the three searches, `found_in`, the company filter, the
  source folder, a missing collection or server;
- the reranker: the best 5 by score, `rrf_position`, question order, resuming from the partial file,
  a score that is not a number, and each broken top-50 file; `score_pairs` keeps the text order
  across sorted batches;
- which collections each module accepts, and that every run is saved in its source folder.

Not tested: `load_reranker()` and `load_model()`, which load the real models.
