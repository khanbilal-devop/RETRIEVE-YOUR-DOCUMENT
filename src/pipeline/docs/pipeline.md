# The pipeline command

One command runs every layer again, in order, from the benchmark's own files:

```bash
docker compose up --build                       # in Docker: the pipeline, the site and both vector stores
python -m src.pipeline                          # without Docker (Chroma and Qdrant must be running)
```

The site (http://localhost:8000) shows the run live on its **Pipeline run** page.

## What it does

| Step | Layer | How | What it compares with the published results |
|---|---|---|---|
| Get the benchmark | 0 | clones [RAG-Multi-Corpus](https://github.com/udayallu/RAG-Multi-Corpus) into `input/` at commit `39071af`, unless it is there | - |
| Get the models | 0 | downloads BGE-M3 (`5617a9f`), bge-reranker-v2-m3 (`953dc6f`) and BM25 into `libraries/embedding_models/`, unless they are there | - |
| Ingestion | 1 | `python -m src.ingestion.runner` | the registry of accepted documents, file by file |
| Parsing | 2 | `python -m src.parsing.runner --source <each>` | every parsed document |
| Chunking | 3 | `python -m src.chunking.runner` | every chunk file |
| Enrichment | 4 | **not run** (GPU cluster): the committed enriched chunks are copied in | - |
| Embedding | 5 | `python -m src.embedding.runner --source <each>` | the chunk ids, and the cosine similarity of every vector with its published one |
| Indexing | 6 | `python -m src.indexing.runner --source <each>` | - (the stores are built from the vectors above) |
| Retrieval | 7 | the four retrieval modules, for every collection | for each question, are the chunks found the same, in the same order? |
| Answering | 8 | **not run** (GPU cluster): the site uses the committed answers | - |
| Evaluation | 9 | the 20 scoring scripts of `experiments/`, on a copy | does each give back the published score file exactly? Optionally a fresh judge run (`--judge`) |

Each layer runs as its own process, with the same command its section of the README gives. The
pipeline sets two environment variables for it:

- `RUN_OUTPUT_DIR`: every path under `output/` in `default.yaml` points into the run folder instead
  (`src/config/config.py`), so a layer writes its own copy and never over the published results.
- `QUESTION_LIMIT`: retrieval searches only the first N questions (`--questions N`).

In Docker the published results are also mounted read only, so no container could write over them.

## Options

| Option | Environment / `.env` | Default | Meaning |
|---|---|---|---|
| `--sources` | `PIPELINE_SOURCES` | `all` | some of `md,docx,pymupdf,docling` |
| `--questions` | `PIPELINE_QUESTIONS` | `all` | how many of the 1,071 questions retrieval searches |
| `--judge` | `PIPELINE_JUDGE` | none | judge the committed answers again with this model at the end (costs API money with Claude) |
| `--judge-questions` | `JUDGE_QUESTIONS` | `100` | how many questions that judge run covers |
| `--run-dir` | - | `output/pipeline_run` | where the run writes; a published folder is refused |
| `--restart` | - | - | delete the run folder (only one with a `report.json`) and start again |

`CHROMA_HOST`, `CHROMA_PORT` and `QDRANT_URL` say where the stores run (Docker sets them to its own
containers; without Docker they default to `localhost:8000` and `http://localhost:6333`).

## Safe to stop and run again

`report.json` in the run folder holds the state of every step and is saved after each change. The
same command again skips the steps that are done and goes on from the first one that is not. A run
folder made with other options is not mixed in: the command stops and says to add `--restart` or
pick another `--run-dir`. Ctrl+C or `docker compose down` marks the step `stopped` in the report;
the same command carries on from it. A failed step stops the run (every later layer reads its output); the
report and the terminal name the command that failed and its log (`logs/<step>.log`). The exit code
is 0 when every step worked and 1 otherwise.

## How long it takes

On a laptop CPU (Docker gets no GPU), the slow parts are Docling parsing the 236 PDFs, BGE-M3
embedding about 12,000 chunks three ways, and the reranker reading 50 chunks for each of 1,071
questions per source. Measured on a 10-core MacBook in Docker: embedding one chunk type of one source
took about 14 minutes and the reranker about 20 seconds a question, so a full run takes more than a
day. Without Docker the Mac's GPU is used (embedding about five times faster). A short run,
`--sources md --questions 20`, took 54 minutes in Docker and 7 minutes without it, and matched the
published files at every layer it ran. The first run also downloads about 5 GB of models.

## What one command cannot do, and why

A RAG pipeline is a chain: each layer reads the output of the one before it. Two links of this
chain cannot run on one ordinary machine:

- **Layer 4, enrichment.** Qwen2.5-32B wrote a summary and questions for each of the 11,984 chunks,
  on one NVIDIA H200 GPU (141 GB) of Northeastern's Explorer cluster with vLLM, as a Slurm job. The
  pipeline copies the committed enriched chunks in; its chunking step shows that the chunks it makes
  are the same ones they were made from.
- **Layer 8, answering.** Seven models of 7 to 32 billion weights wrote 84 answer sets of 1,071
  answers each, on the same cluster. The site uses the committed answers; the retrieval step shows
  how close this run's retrieval is to the retrieval those answers were given.
- **The published judge labels** were made by Claude Sonnet run by hand in Claude Code, one agent per
  batch. The pipeline re-scores them (layer 9) and can judge the answers again with `--judge`, which
  gives a new set of labels next to the published one.

Small differences from the published files are expected and reported, not hidden: Docling and the
embedding model can round numbers differently on another processor, so a vector can differ in its
last digits and a question can find its fifth chunk in another order.

## Files

| File | What it does |
|---|---|
| `__main__.py` | the command line, the guard on the run folder, and the loop over the steps |
| `steps.py` | each step's work, and why the GPU layers are not run |
| `sources.py` | the four sources and the name each layer gives them |
| `prepare.py` | gets the benchmark and the models (`python -m src.pipeline.prepare dataset\|models`) |
| `compare.py` | compares a run's files, vectors and retrieval with the published ones |
| `evaluation.py` | runs the scoring scripts on a copy of `experiments/` |
| `report.py` | reads and writes `report.json` |

Tests: `tests/pipeline/` (and `tests/app/test_pipeline_page.py` for the site's page).
