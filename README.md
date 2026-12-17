# RETRIEVE-YOUR-DOCUMENT

A retrieval-augmented generation (RAG) system that answers questions from company documents, with
the passages it used as sources, or with "I could not find the answer in the provided documents."

It is a CS 5130 project (Northeastern University, Fall 2026) by Khan Ahmed and Arunachalam Thyagarajan.
It runs on the **RAG-Multi-Corpus** benchmark: five fictional companies (Aventro Motors, Cendara
University, CloudWay-24, Velvera Technologies, ZX Bank), their documents in Markdown, DOCX and PDF,
and 1,071 benchmark questions. The dataset is its own repository:
[github.com/udayallu/RAG-Multi-Corpus](https://github.com/udayallu/RAG-Multi-Corpus).

The project is a **controlled experiment**. Every layer has a few options, and the full grid is built
and scored, so we can say which choice changes the answers and by how much:

- 4 document sources: Markdown, DOCX, PDF parsed with PyMuPDF, PDF parsed with Docling
- 3 chunk types: plain, plain with the heading path, and enriched (path + summary + questions + keywords)
- 7 answering models: Qwen3-32B, Qwen3-32B-FP8, Qwen3-30B-A3B, Qwen3-8B, Mistral-Small-3.2-24B, Qwen2.5-32B, Qwen2.5-7B
- = 84 answer sets, each answering all 1,071 questions (89,964 answers), every one scored by an LLM judge

![The architecture: the index is built once per document source (ingest, parse, chunk, enrich, embed and index), then each question is retrieved, answered, judged and scored](images/architecture.png)

**Main findings** (details in [Results](#results)):

1. The heading path in front of each chunk is the big win: about **+26 points** (out of 100) for every model and format.
2. LLM enrichment on top of the path adds only about +0.3 points, for an extra LLM pass over every chunk.
3. A newer model generation beats a bigger model: Qwen3-8B scores 8.2 points above Qwen2.5-7B, but Qwen3-32B scores the same as Qwen3-8B. The four Qwen3 models tie at about 78.
4. The document format matters little (spread 3.6 points); the chunk type matters most (26.0), then the model (8.3).

![Answer score by chunk type for each of the 7 models: plain about 53 to 62, with path 78 to 87, enriched 78 to 87](images/score_by_chunk_type.png)

## Run it

Everything runs from the repository folder. On a new machine, get the code first. For the Docker
commands, Docker must be installed and running (on a Mac or Windows, open Docker Desktop first):

```bash
git clone https://github.com/khanbilal-devop/RETRIEVE-YOUR-DOCUMENT.git
cd RETRIEVE-YOUR-DOCUMENT
```

There are three ways to run it:

| Way | What you get | Needs |
|---|---|---|
| [1. The whole pipeline, one command](#1-the-whole-pipeline-one-command) | every layer run again from the benchmark's files, each output compared with the published one, and the results site showing the run live | Docker; about an hour for a short run, more than a day for a full one on a laptop CPU |
| [2. The published results](#2-the-published-results) | the results site, read from the committed files | Docker, or Python 3.9 or newer; no key |
| [3. A fresh judge run](#3-a-fresh-judge-run) | the committed answers judged again by a Claude or Ollama model you pick, next to the published judge | an Anthropic API key in `.env`, or Ollama |

To call the code from your own Python instead, see [Use the code from Python](#use-the-code-from-python).

### 1. The whole pipeline, one command

```bash
docker compose up --build              # then open http://localhost:8000/pipeline
```

This starts four containers from one image, with every library at its pinned version
([Library versions](#library-versions)):

- **pipeline** runs `python -m src.pipeline`: it gets the benchmark (cloned at a pinned commit) and the
  models (pinned versions), then runs layers 1 to 9 in order, each with its own runner. Every layer
  writes into `output/pipeline_run/`, and after each one the pipeline compares what it made with the
  published files. Its container stops when the run ends (exit code 0, or 1 if a step failed).
- **app** is the results site. Its **Pipeline run** page shows the run step by step while it goes:
  which layer ran here and which used a committed result, how long each took, and how its output
  compares with the published one. The other pages show the published results.
- **chroma** and **qdrant** are the two vector stores, new and empty, filled by the run's own indexing step.

The published results in `output/` are mounted read only, so no container can write over them. The
models (about 5 GB, downloaded on the first run) stay in `libraries/`, and the benchmark in `input/`.

Docker gets no GPU, so everything runs on the CPU, and a full run (all four sources, all 1,071
questions) is slow: on a 10-core MacBook, embedding one chunk type of one source took about 14 minutes
and the reranker about 20 seconds a question, so a full run takes more than a day. Without Docker, on
a Mac, the same steps use the Mac's GPU (embedding is about five times faster). For a short run, put these two
lines in `.env` (`cp .env.example .env` first):

```
PIPELINE_SOURCES=md
PIPELINE_QUESTIONS=100
```

Stop it with Ctrl+C (or `docker compose down`). The same command carries on where it stopped: the
steps that are done are skipped. To start again from the beginning, delete `output/pipeline_run/`.

Without Docker, install the pinned libraries (`pip install -r requirements.lock`), start Chroma and
Qdrant ([Layers 5 and 6](#run-each-layer-by-hand)), then run `python -m src.pipeline` (options:
`--sources md --questions 100`, `--judge <model>`, `--restart`; details in
[src/pipeline/docs/pipeline.md](src/pipeline/docs/pipeline.md)). Use stores of their own: the run's
indexing step replaces the collections of the same names.

**What a short run gave** (Markdown only, 20 questions; `PIPELINE_SOURCES=md`, `PIPELINE_QUESTIONS=20`).
In Docker it took 54 minutes (45 of them embedding); without Docker on a MacBook, 7 minutes:

| Layer | Compared with the published files |
|---|---|
| 1: ingestion | 5 of 5 registries the same |
| 2: parsing | 234 of 234 parsed documents the same |
| 3: chunking | 234 of 234 chunk files the same |
| 5: embedding | 3 × 2,916 vectors, every one with cosine similarity 1.000000 to its published vector |
| 7: retrieval | plain, with path and enriched: 20 of 20 questions found the same top 5 chunks, in the same order (the chunks the answers read); before reranking, 9 of 20 enriched top-50 lists were in the same order (they differ only from rank 16 down) |
| 9: evaluation | 20 of 20 scoring scripts gave back the published scores exactly |

A full run has not been done in Docker (it takes more than a day on a laptop CPU).

### What the one command cannot run, and why

A RAG pipeline is a chain: each layer reads the output of the one before it. Two links of this chain
ran on a GPU cluster, so one command on one machine cannot make them again; the pipeline uses their
committed results there, and says so on the Pipeline run page:

| Layer | Why it is not run | What the pipeline does instead |
|---|---|---|
| 4: enrichment | Qwen2.5-32B-Instruct wrote a summary and questions for each of the 11,984 chunks, with vLLM on one NVIDIA H200 (141 GB) of Northeastern's Explorer Slurm cluster. The model's weights alone take about 64 GB of GPU memory; on a CPU it would take weeks. | copies the committed enriched chunks; its chunking step shows that the chunks it makes are the ones they were made from |
| 8: answering | 7 models of 7 to 32 billion parameters wrote 84 answer sets of 1,071 answers each, on the same cluster. | the site uses the committed answers; its retrieval step shows how close the new retrieval is to the one those answers read |
| 9: the published judge labels | Claude Sonnet, run by hand in Claude Code, one agent per batch of about 20 questions, in six rounds. | re-runs every scoring script on the committed labels and checks each gives back the published scores; `PIPELINE_JUDGE` adds a fresh judge run |

The job files for the two GPU layers are in `src/enrichment/cluster/` and `src/answering/cluster/`;
they use the cluster's own folders and vLLM environment, so they need an account there.

Small differences from the published files are expected and are reported, not hidden: Docling and
the embedding model can round differently on another processor, so a vector can differ in its last
digits and a question can find its fifth chunk in another order. The answers and the enrichment were
made at temperature 0, but GPU runs are not certain to repeat word for word on other hardware or
another vLLM version, and an LLM judge does not always give the same label twice.

### 2. The published results

```bash
docker compose up --build app          # only the site, then open http://localhost:8000
python3 -m src.app                     # the same without Docker (on Windows: python -m src.app)
```

No settings and no key are needed. Without Docker nothing has to be installed either, as the site
uses only Python's standard library; if port 8000 is taken, see [Port already in use](#port-already-in-use).

The site has seven pages: an overview (which choice moves the score most, the main findings), chunk
types (how often each chunk type's top 5 held every fact, and what the answers scored for complete,
partial and missing retrieval), beyond retrieval (where the model still matters when every fact was
retrieved, with worked examples), models, the judge (its checks and any fresh runs), the method, and
the pipeline run (the latest run of the one command, step by step).

The models behind these results:

- **The answers:** 7 open models, Qwen3-32B, Qwen3-32B-FP8, Qwen3-30B-A3B, Qwen3-8B,
  Mistral-Small-3.2-24B-Instruct-2506, Qwen2.5-32B-Instruct and Qwen2.5-7B-Instruct, run with vLLM
  on a GPU cluster (layer 8). Each answered all 1,071 questions from each of the 12 retrieval runs
  (4 formats x 3 chunk types): 84 answer sets.
- **The labels** (correct, partly, wrong, no answer): **Claude Sonnet** as the judge, run by hand
  through Claude Code, one agent per batch of about 20 questions, with the rules in
  [judge_prompt.md](experiments/answering/judge_answers/judge_prompt.md), in six rounds (details in
  [experiments/answering/judge_answers/](experiments/answering/judge_answers/README.md)). It was not
  told which model wrote which answer. No person has checked the judge.
- **Before that:** the chunks were enriched by Qwen2.5-32B-Instruct and embedded with BGE-M3, and
  the enriched chunks were reranked with bge-reranker-v2-m3.

### 3. A fresh judge run

A fresh run judges the committed answers again with a judge model you pick, on a fixed sample of
questions (100 unless you say otherwise), then starts the same site: the run is on the Judge page,
next to the published judge on the same questions. Its settings go in `.env`, a settings file that
git and Docker leave out, so your key stays on your machine. Make it from the template:

```bash
cp .env.example .env                   # then open .env and fill in the lines for your judge
```

| Line in `.env` | 2. Claude judge | 3. Ollama judge |
|---|---|---|
| `JUDGE_MODEL` | `claude-sonnet-5-5` (or `claude-opus-5-5`, `claude-haiku-5-5`) | `ollama:<model>`, for example `ollama:qwen3:8b` |
| `ANTHROPIC_API_KEY` | your API key ([create one](https://platform.claude.com/keys/api-keys)) | leave empty |
| `OLLAMA_HOST` | leave empty | leave empty for Ollama on this machine; for Ollama on another machine, its address, e.g. `http://192.168.1.20:11434` |
| `JUDGE_QUESTIONS` | how many questions: a number, or `all` (1,071); empty means 100 | the same |
| `APP_PORT` | leave empty (port 8000), or another port if 8000 is taken ([Port already in use](#port-already-in-use)) | the same |

Then run it:

```bash
docker compose run --build --rm --service-ports app --fresh-judge      # then open http://localhost:8000
python3 -m src.app --fresh-judge                                       # the same without Docker
```

- **Claude without Docker** also needs the `anthropic` package: `pip install -r requirements-app.txt`.
  Instead of a key in `.env`, you can sign in once with `ant auth login` (Docker cannot see that
  sign-in). A Claude run costs API money: try `--questions 5` first.
- **Ollama:** start it and pull the model first, for example `ollama pull qwen3:8b`. With Docker on
  Linux, start Ollama with `OLLAMA_HOST=0.0.0.0 ollama serve` so the container can reach it (that is
  Ollama's own setting, given in the shell that starts Ollama, not the line in `.env`).
- A model or a number on the command line wins over `.env`, for example
  `--fresh-judge claude-haiku-5-5 --questions 20`. `python3 -m src.app --list-judges` lists the
  judge models, and `--no-serve` judges without starting the site.
- The run is saved in `output/judge_runs/<judge>/`: `labels.json` after every question, then
  `scores.json`. A stopped run carries on where it stopped when you run the same command again.

Details: [src/app/docs/app.md](src/app/docs/app.md).

### Port already in use

The site uses port 8000 on this machine (or `APP_PORT`). If another program already listens there,
often an earlier `python3 -m src.app` or this site still running in Docker, the site cannot start:

- Without Docker, `python3 -m src.app` stops at once and says so, with what to do.
- Docker notices only at the very end of `docker compose up --build`, after the build, where the
  error is easy to miss. It reads like one of these (the first when another program holds the port,
  the second when another container does):

  ```
  Error response from daemon: ports are not available: exposing port TCP 0.0.0.0:8000 -> 127.0.0.1:0: listen tcp 0.0.0.0:8000: bind: address already in use
  Error response from daemon: failed to set up container networking: ... Bind for 0.0.0.0:8000 failed: port is already allocated
  ```

  To get the clear message before Docker starts, check the port first:

  ```bash
  python3 -m src.app --check-port && docker compose up --build
  ```

Find what is using the port, then fix it one of two ways:

```bash
lsof -nP -iTCP:8000 -sTCP:LISTEN       # the program on port 8000 (Windows: netstat -ano | findstr :8000)
docker compose ps                      # is this site's container running, and on which port?
```

1. Stop that program: Ctrl+C in its window, `kill <PID>` with the PID that `lsof` shows, or
   `docker compose down` if it is this site in Docker.
2. Or use another port: `APP_PORT=8003 docker compose up --build` (or put `APP_PORT=8003` in `.env`),
   or `python3 -m src.app --port 8003` without Docker; then open http://localhost:8003.

A 200 from http://localhost:8000 (a page that loads) does not prove that Docker is serving the site:
another program on the port can answer there instead, and on a Mac a second server can even start on
127.0.0.1:8000 while Docker holds the port. `docker compose ps` shows whether the container is
running and which port it uses.

## Use the code from Python

`src/` is a Python package: every folder in it has an `__init__.py`, and each layer is a subpackage
(`src.parsing`, `src.chunking`, ...). From the repository folder, with the libraries installed
([Setup](#setup)), its functions can be imported and called directly. These examples need no model,
no GPU and no vector store; the last two read the committed results.

```python
# 1. Parse Markdown into sections and blocks (layer 2)
from src.parsing.md.md_parser import parse_markdown, nest_blocks

text = "# Warranty\n\nThe battery is covered for 8 years.\n\n## Exclusions\n\n- Accident damage\n- Racing\n"
document = nest_blocks(parse_markdown(text))
print(document["sections"][0]["title"])                 # Warranty

# 2. Turn a parsed document into chunks, each with its heading path (layer 3)
import json
from src.chunking.chunk_builder import build_chunks

with open("output/parsed/Aventro Motors/md/traction control.json", encoding="utf-8") as handle:
    parsed = json.load(handle)
chunks = build_chunks(parsed)
print(len(chunks), "chunks; the first is under:", chunks[0]["path"])
# 13 chunks; the first is under: Traction Control > What is Traction Control?

# 3. Read a path from the settings in default.yaml (config)
from src.config.config import load_config, path_setting
from src.config.constants import CHUNKS_DIR

print(path_setting(load_config(), CHUNKS_DIR))           # .../output/chunks

# 4. Score the published answers and compare two chunk types, with a 95% interval (evaluation)
from src.app.published import published_labels
from src.app.gaps import gap, mean_score, sets_where

labels = published_labels()                              # 84 answer sets x 1,071 questions
with_path = sets_where(labels, chunks="with path")
plain = sets_where(labels, chunks="plain")
print(round(mean_score(labels, with_path), 1))           # 84.2 (out of 100)
print(gap(labels, with_path, plain))                     # {'gap': 25.7, 'low': 23.5, 'high': 28.0}
```

Each layer's main functions are described in its own `docs/` folder (listed in [Folders](#folders)),
and each runner (`python -m src.<layer>.runner`) shows how they are put together.
`tests/test_package.py` runs this block, so these examples stay true.

## Tests and code coverage

The whole test suite runs with one command from the repository folder; `pytest.ini` points pytest at
`tests/`, so nothing else is needed:

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # once: the project's environment
pip install -r requirements.lock                         # once: includes pytest and pytest-cov

pytest                     # all 1,192 tests, about a minute and a half
pytest --cov               # the same, plus the code coverage report, a few minutes
pytest tests/chunking      # one layer's tests only
```

**Result:** 1,190 tests pass and 2 are marked as known failures (`xfail`). **Code coverage is 99%**:
6 of 6,779 lines are never run. Every line of `src/` is covered (100%); the 6 lines left are in the
experiment scripts and cannot be reached with the committed data: a folder path that exists only on
the GPU cluster, branches the data never takes (for example an answer cut off by the token cap among
the sampled questions), and a check on the benchmark authors' files. Coverage settings are in
`.coveragerc`; it also counts the scripts that the tests run as separate programs.

| Test folder | Tests | What they check |
|---|---|---|
| `tests/config/` | 6 | settings and paths read from `default.yaml`, and the run folder of a pipeline run |
| `tests/ingestion/` | 32 | file ids, names, format checks, rejected files |
| `tests/parsing/` | 178 | each parser (Markdown, DOCX, PyMuPDF, Docling) on small made-up files and on the real documents |
| `tests/chunking/` | 118 | every chunking rule, bad input, and that a fresh run gives the committed chunks |
| `tests/enrichment/` | 181 | the three prompts, reply checks and full runs with a stand-in model; the committed enriched chunks against the rules |
| `tests/embedding/` | 46 | the text of each chunk type, saving vectors, and that the committed vectors match the chunks |
| `tests/indexing/` | 62 | loading Chroma and Qdrant (in memory) and every stop on bad input |
| `tests/retrieval/` | 58 | every retrieval step with in-memory stores and stand-in models, the RRF merge and the reranker |
| `tests/answering/` | 180 | the answer prompt and record, full runs with a stand-in vLLM, the Slurm job's checks, the 84 committed answer sets |
| `tests/app/` | 162 | every page of the results site (with the Pipeline run page), the charts, the fresh judge run, `.env`, the port check |
| `tests/pipeline/` | 62 | the pipeline command: its options, the guard that keeps a run off the published results, carrying on after a stop (Ctrl+C or `docker compose down`), a failing step, the comparisons, getting the benchmark |
| `tests/experiments/` | 102 | every scoring script and batch maker re-run on a copy gives the committed files; each stops clearly on broken input |
| `tests/test_package.py` | 5 | every code folder of `src/` has an `__init__.py`, and the examples in [Use the code from Python](#use-the-code-from-python) run and print what they say |

Every layer has negative tests (bad input must stop with a message that names the file and the fault)
and tests against the committed data (`test_*_on_real_data.py`). The tests need no GPU and no model
download: models and vector stores are replaced by stand-ins or in-memory versions. Tests that need
the git-ignored data (`input/`, `libraries/`, `output/indexes/`) skip when it is not there, and the
check of the real Qdrant store skips when the Qdrant server (`docker start qdrant`) is not running,
so a fresh clone runs the rest. The counts above are with all of that in place.

## Architecture: the nine layers

The system is nine layers, each in its own folder, each reading the output of the one before it
(the diagram at the top shows how they connect):

| # | Layer | Folder | What it does | Output |
|---|---|---|---|---|
| 1 | Ingestion | `src/ingestion/` | Registers every dataset file with an id (SHA-256 of its bytes) and a normalized name; rejects bad files | `output/registry/` |
| 2 | Parsing | `src/parsing/` | Turns each file into typed blocks (paragraph, list, table...) nested by heading: Markdown, DOCX, PDF (PyMuPDF), PDF (Docling) | `output/parsed/` |
| 3 | Chunking | `src/chunking/` | Merges blocks into chunks by fixed rules; each chunk keeps its heading path and its location | `output/chunks/` |
| 4 | Enrichment | `src/enrichment/` | Adds a summary, questions, keywords and related words to every chunk, using Qwen2.5-32B-Instruct (GPU job) | `output/enriched_chunks/` |
| 5 | Embedding | `src/embedding/` | BGE-M3 vectors for each chunk variant (plain, with path, summary and questions) | `output/embeddings/` |
| 6 | Indexing | `src/indexing/` | Loads the vectors into Chroma (plain, with path) and Qdrant (enriched: 2 dense vectors + a BM25 keyword index) | `output/indexes/` (git-ignored) |
| 7 | Retrieval | `src/retrieval/` | Top 5 chunks per question, searched inside the question's own company; enriched chunks are searched three ways, fused with RRF, and reranked | `output/retrieval/` |
| 8 | Answering | `src/answering/` | A model reads the question and its 5 chunks and answers with sources (vLLM GPU job), for each of the 7 models | `output/answers/` |
| 9 | Evaluation | `experiments/` | LLM-judge labels for the answers, scores with 95% intervals, comparisons | `experiments/answering/judge_answers/` |

Numbers: 234 Markdown documents (2,916 chunks), 236 DOCX (2,898), 236 PDFs parsed with PyMuPDF (3,174)
and with Docling (2,996). 11,984 chunks in all, every one enriched. The benchmark's HTML and PPTX
files are not used (see [Known gaps](#known-gaps-and-ideas)).

Key design choices:

- **One layer = one folder** in `src/<layer>/`, with its tests in `tests/<layer>/` and its docs in `src/<layer>/docs/`; enrichment and answering keep their Slurm jobs (and enrichment its logs) in `src/<layer>/cluster/`. A layer reads the output of the one before it, so each can run alone.
- **One parsed block = one chunk.** A list or a table stays whole. Every chunk carries `path`, the chain of parent headings, as its own field.
- **The company filter.** The benchmark names the company of each question, so retrieval only searches that company's chunks. Every file in `output/retrieval/` is made this way. (The answer files still carry the old run name, e.g. `plain_chunks_filtered_answers.json`. The older runs without the filter were removed and are in git history at `581fda5`.)
- **Three chunk types** ("variants"), embedded with BGE-M3 (1,024 numbers per chunk):
  - `plain`: the chunk text only
  - `with_path`: the heading path, then the text
  - `enriched`: path + text + summary + questions + keywords + related words. In Qdrant it has a text vector, a summary+questions vector and a BM25 keyword index; the three searches are merged with reciprocal rank fusion (RRF) into a top 50, and the `BAAI/bge-reranker-v2-m3` cross-encoder picks the best 5.
- **Answer prompt.** The model may use only the 5 passages, must cite them as `(Sources: [1], [3])`, and must reply with exactly `I could not find the answer in the provided documents.` if the passages do not hold the answer. Answers are capped at 600 new tokens (`MAX_NEW_TOKENS`).

## Folders

```
README.md  default.yaml  pytest.ini  .coveragerc
requirements.txt  requirements.lock  requirements-app.txt   the libraries, at pinned versions (see Library versions)
Dockerfile  docker-compose.yml  .dockerignore   the whole project in Docker: the pipeline, the site, Chroma and Qdrant
.env.example       the settings of a pipeline run and a fresh judge run (copy it to .env, which git and Docker leave out)
src/               all the code, one folder per layer (src/<layer>/); a Python package, with an __init__.py in every code folder
  config/          shared settings code; every path comes from default.yaml (keys named in src/config/constants.py)
  ingestion/       layer 1   ingest.py, runner.py, docs/ingestion.md
  parsing/         layer 2   md/, docx/, pdf/ (pymupdf_parser, docling_parser), one runner per source, common.py (shared steps), runner.py (picks the source), docs/parsing.md
  chunking/        layer 3   chunk_builder.py, runner.py, docs/ (chunking.md, rules_for_chunking.md)
  enrichment/      layer 4   run_full.py (GPU), fix_unreadable_replies.py, steps/ (the 3 prompts), cluster/ (Slurm jobs, logs), docs/
  embedding/       layer 5   embed_chunks.py, runner.py, docs/embedding.md
  indexing/        layer 6   load_chroma.py, load_qdrant.py (and the BM25 keyword index), runner.py, docs/indexing.md
  retrieval/       layer 7   one folder per chunk type: plain/, with_path/ (Chroma), enriched/ (Qdrant: retrieve_top50.py, rerank_top5.py);
                             common.py (the questions and the Chroma search shared by plain and with_path), docs/retrieval.md
  answering/       layer 8   run_answer.py (GPU, vLLM), cluster/slurm/answer.sbatch, docs/answering.md
  pipeline/        the single command for every layer: __main__.py (options, the step loop), steps.py, sources.py,
                   prepare.py (benchmark and models), compare.py (a run against the published files),
                   evaluation.py (the scoring scripts on a copy), report.py, docs/pipeline.md
  app/             the results site: published.py (reads the results), gaps.py (paired differences),
                   judge.py (fresh judge run), settings.py (reads .env), port_check.py (is the port free?),
                   layout.py and charts.py (page frame, SVG charts), pages/ (one module per page), server.py, docs/app.md
tests/             one test folder per layer (tests/<layer>/), listed in pytest.ini; test_package.py checks the package and the README examples
libraries/         embedding_models/: BGE-M3, the reranker and BM25, downloaded on first use (git-ignored)
input/             the RAG-Multi-Corpus clone: datasets/ (the documents and the question file), bechmark/ (git-ignored, see Setup)
output/
  registry/        layer 1 output, one registry.jsonl per company and format
  parsed/          layer 2 output, one JSON file per document
  chunks/          layer 3 output, one JSON file of chunks per document
  enriched_chunks/ layer 4 output: the chunks plus an "enrichment" block
  embeddings/      layer 5 output: <variant>/<source>/ with vectors.npy, ids.json, info.json
                   (plain_chunk, plain_chunk_with_path, summary_questions x md, docx, pymupdf, docling)
  indexes/         layer 6 output: chroma_db/ and qdrant_storage/, the vector stores (git-ignored, rebuilt from the vectors)
  retrieval/       layer 7 output: <md|docx|pymupdf|docling>/ with plain_chunks_top5.json, chunks_with_path_top5.json,
                   enriched_chunks_top50.json and enriched_chunks_reranked_top5.json
  answers/         layer 8 output: <format>/<model>/ (the 84 answer sets)
  judge_runs/      fresh judge runs started from the results command: <judge>/labels.json and scores.json
  pipeline_run/    a run of the pipeline command (git-ignored): every layer's output made again, logs/, report.json
experiments/
  enrichment/      how we picked the enrichment model (4 models, 50 chunks)
  retrieval/       our retrieval next to the benchmark authors' (100 questions)
  answering/       the judge: prompts, batches, labels, scores; answers by retrieval verdict (retrieval_vs_answer/)
images/            the diagrams and charts in this README, drawn from the committed results
presentation/      the 10-slide deck (retrieve_your_document.pptx; the folder is git-ignored, the file was force-added)
```

`<format>` under `output/answers/` is `md`, `docx`, `pdf_pymupdf` or `pdf_docling`.

## Setup

This section and [Run each layer by hand](#run-each-layer-by-hand) are for working on the code
without Docker. To run everything, the [one command](#1-the-whole-pipeline-one-command) does these
steps by itself; to see the results or judge them again, see [Run it](#run-it).

You need Python 3.12 and (for the vector stores) Docker. Embedding and reranking are faster on a GPU
(a Mac's GPU is used when there is one) but run on any laptop. Enrichment and answering need a big GPU
and were run on a Slurm cluster ([why](#what-the-one-command-cannot-run-and-why)).

```bash
git clone https://github.com/khanbilal-devop/RETRIEVE-YOUR-DOCUMENT.git
cd RETRIEVE-YOUR-DOCUMENT
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock                   # every library at its pinned version

python -m src.pipeline.prepare dataset             # clone the benchmark into input/ (pinned commit)
python -m src.pipeline.prepare models              # BGE-M3, the reranker and BM25 into libraries/ (pinned versions)
```

The dataset is its own git repository and is git-ignored here; its documents are then in
`input/datasets` and the questions in `input/datasets/evaluation_queries.csv`. The models (about
5 GB) go into `libraries/embedding_models/`, git-ignored too.

### Library versions

Every library is pinned to the exact version the results were made with, so a new install gets the
same code:

- `requirements.txt` lists the libraries the project uses directly, each with `==`.
- `requirements.lock` lists every library they pull in as well (about 180), also with `==`, for Linux
  and macOS; on Linux, torch is its CPU build. The Docker image installs from it, and so should a new
  `.venv`. To change a version, change `requirements.txt`, then make the lock again with the command in
  its header.
- `requirements-app.txt` is the one library the results site needs without the rest (`anthropic`, for a fresh judge run).
- The two Hugging Face models are pinned to a commit of their repository (`MODEL_REVISION` in
  `src/embedding/embed_chunks.py`, `RERANKER_REVISION` in `src/retrieval/enriched/rerank_top5.py`),
  the benchmark to a commit of its repository (`src/pipeline/prepare.py`), and Chroma and Qdrant to
  one image version each (`docker-compose.yml`).

All results are already in the repo (chunks, enriched chunks, vectors, retrieval files, answers,
judge labels), so you can read and analyse them without running any layer.

## Run each layer by hand

Everything is run from the repo root with `python -m`. Paths come from `default.yaml`. These are the
commands the pipeline runs for each layer ([one command](#1-the-whole-pipeline-one-command) runs
them all, into its own folder); run by hand, a layer writes into `output/`, over the published
results, so use them to work on a layer, not to check the results.

```bash
pytest                                         # all 1,192 tests; pytest --cov adds coverage (see Tests and code coverage)

# layers 1 to 3 (laptop)
python -m src.ingestion.runner
python -m src.parsing.runner                   # all four sources (add --source md|docx|pdf_pymupdf|pdf_docling for one)
python -m src.parsing.md.md_runner             # or run one source's runner directly: Markdown
python -m src.parsing.docx.docx_runner         # DOCX
python -m src.parsing.pdf.pymupdf_runner       # PDF, PyMuPDF
python -m src.parsing.pdf.docling_runner       # PDF, Docling
python -m src.chunking.runner                  # all four sources
```

**Layer 4, enrichment (GPU, Slurm).** `src/enrichment/cluster/slurm/run_full.sbatch` runs `src/enrichment/run_full.py`
with vLLM on one H200 (about 12 minutes for the first full run). It skips documents that already have a
result, so a second job continues where the first stopped. `src/enrichment/fix_unreadable_replies.py`
and `REPAIR=1` re-ask the model for replies that could not be read. The paths inside the job files are
the cluster's own; the results are already in `output/enriched_chunks/`.

**Layers 5 and 6, embedding and indexing.** Start the vector stores, embed (layer 5), then load (layer 6). Every source is handled the same way:

```bash
chroma run --path output/indexes/chroma_db --port 8000   # plain and with-path chunks
docker start qdrant                                 # enriched chunks, port 6333 (first time: docker run -d --name qdrant -p 6333:6333 -v "$PWD/output/indexes/qdrant_storage":/qdrant/storage qdrant/qdrant)

python -m src.embedding.runner                      # layer 5: all 4 sources x 3 variants -> output/embeddings/<variant>/<source>/vectors.npy
                                                    #   (skips what exists; --source, --variant, --force, --limit 20 for a try)
python -m src.indexing.runner                       # layer 6: load them into Chroma and Qdrant (--store chroma|qdrant, --source)
```

Collections: Chroma `plain_chunks`, `chunks_with_path` and the same with `_docx`, `_pymupdf`, `_docling`;
Qdrant `enriched_chunks` with the same suffixes.

**Layer 7, retrieval** (the matching server must be running). One module per chunk type; with no name it
searches the Markdown collection, and a collection name picks another source:

```bash
python -m src.retrieval.plain.retrieve_top5                    # Chroma -> output/retrieval/md/plain_chunks_top5.json
python -m src.retrieval.with_path.retrieve_top5                # Chroma -> chunks_with_path_top5.json
python -m src.retrieval.enriched.retrieve_top50                # Qdrant, 3 searches + RRF -> enriched_chunks_top50.json
python -m src.retrieval.enriched.rerank_top5                   # reranker -> enriched_chunks_reranked_top5.json (resumable)
python -m src.retrieval.plain.retrieve_top5 plain_chunks_docling   # other sources: add _docx, _pymupdf or _docling (-> output/retrieval/docling/)
```

**Layer 8, answering (GPU, Slurm).** Upload one retrieval file and `src/answering/run_answer.py` to the
cluster, then submit `src/answering/cluster/slurm/answer.sbatch` with the model folder (`MODEL_PATH`), and
optionally `INPUT_FILE` and `OUT_ROOT`, in `--export`. It uses vLLM 0.11.2 on one H200, saves partial
results every 100 questions and continues after a cut-off. The result is
`<OUT_ROOT>/<model>/<collection>_answers.json` plus a `run_log.jsonl` line per run (load time,
generation time, number of "could not find" answers, number cut off at the token cap).

**Layer 9, judging.** See [experiments/answering/judge_answers/README.md](experiments/answering/judge_answers/README.md).
The judge was Claude Sonnet, run as one Claude Code agent per batch, so rerunning needs a Claude Code
session; the batches, the instructions (`judge_prompt.md`) and all labels are committed.

## Data formats

**A chunk** (`output/chunks/<company>/<source>/<doc_key>.json` is a list of these; the enriched files add `enrichment`):

```json
{
  "id": "<sha256 of the file>_<n>",
  "text": "the chunk text",
  "path": "Heading > Subheading",
  "doc_key": ["document name"],
  "company": "ZX Bank",
  "format": "md",
  "locations": [{"line": 3, "heading": "..."}],
  "enrichment": {"summary": "...", "questions": ["..."], "keywords": ["..."], "related_words": ["..."]},
  "missing": []
}
```

Markdown locations are lines, PDF locations are pages, DOCX locations are positions. The fields and
rules are in [src/chunking/docs/rules_for_chunking.md](src/chunking/docs/rules_for_chunking.md) and
[src/enrichment/docs/rules_for_enrichment.md](src/enrichment/docs/rules_for_enrichment.md).

**A retrieval file** is `{"collection", "top_k", "questions": [...]}`. Each question is
`{"id": "q0001", "company", "type", "question", "supporting_facts", "retrieved": [{"rank", "chunk_id", "text", "path", ...}]}`.
Question ids `q0001` to `q1071` follow the order of `evaluation_queries.csv` after dropping repeated
(company, question) pairs: 1,252 rows become 1,071 questions. The supporting facts are never shown to the answering model.

**An answers file** is `{"model", "collection", "top_k", "answers": [{"id", "company", "type", "question", "answer", "finish_reason", "retrieved_chunk_ids"}]}`.
`finish_reason: "length"` means the 600-token cap cut the answer. The answers end with `(Sources: [1], [3])`,
the numbers being the ranks of the chunks used.

## Results

### Retrieval (100 questions, top 5, one judge for all systems)

| System | Top 5 has a useful chunk | Recall | MRR |
|---|---|---|---|
| Authors, normal chunks | 96 | 0.882 | 0.809 |
| Authors, fewer-token chunks | 83 | 0.740 | 0.728 |
| Ours, plain | 64 | 0.568 | 0.480 |
| Ours, with path | 95 | 0.883 | 0.811 |
| Ours, enriched, reranked | 94 | 0.878 | 0.841 |
| Ours, enriched, reranked, company filter | 93 | 0.868 | 0.831 |

With the heading path we match the benchmark authors' chunks (cut by GPT-4.1). Details and checks:
[experiments/retrieval/compare_with_authors/README.md](experiments/retrieval/compare_with_authors/README.md).

### Retrieval on all 1,071 questions: did the top 5 hold the whole answer?

![Share of questions whose top 5 held the full answer: plain 39 to 44%, with path 73 to 75%, enriched 71 to 75%, on every format](images/retrieval_by_chunk_type.png)

The heading path lifts the full answer from about 42% to about 74% on every format; enrichment adds
nothing on top. The with-path runs were judged with a cheaper setup (Claude Sonnet at low effort plus
a script pre-check) that was not calibrated against the other two. Details:
[experiments/retrieval/completeness/README.md](experiments/retrieval/completeness/README.md).

### Answering (all 1,071 questions, score out of 100 = correct + 0.5 × partly, 95% interval about ±1.6)

| Model | Overall | Plain | With path | Enriched | Generation time for 1,071 answers |
|---|---|---|---|---|---|
| Qwen3-32B-FP8 | 78.0 | 60.6 | 86.5 | 87.0 | 82 s |
| Qwen3-30B-A3B (mixture of experts) | 78.0 | 61.0 | 86.3 | 86.8 | 26 s |
| Qwen3-8B | 77.9 | 61.5 | 86.3 | 85.9 | 29 s |
| Qwen3-32B | 77.8 | 60.5 | 86.1 | 86.7 | 104 s |
| Mistral-Small-3.2-24B | 75.8 | 58.2 | 84.5 | 84.8 | 89 s |
| Qwen2.5-32B | 72.8 | 54.2 | 81.5 | 82.6 | 102 s |
| Qwen2.5-7B | 69.8 | 53.3 | 78.2 | 77.8 | 24 s |
| **All 7** | | 58.5 | 84.2 | 84.5 | |

Each cell averages the four document sources. Times are one vLLM run on one H200 each.

What it says:

- The four Qwen3 models tie (every gap is 0.3 or less and every interval holds 0). FP8 equals bf16 (+0.3, interval -0.1 to +0.6); the MoE model and the 8B give the same score in about a quarter of the time.
- Generation matters, size does not: Qwen2.5-7B to Qwen3-8B is +8.2 (+7.1 to +9.3), Qwen3-8B to Qwen3-32B is +0.2.
- Heading path minus plain is +24.7 to +27.3 for every model. Enriched minus path is +0.3 on average and slightly negative for the 7-8B models.
- Format: Markdown 76.7, DOCX 77.1, PDF with Docling 75.6, PDF with PyMuPDF 73.6 (average of the 7 models). The PDF parser is the only format choice that costs points.
- By question type, only Analytical has a clear winner (Qwen3-8B, 86.5). Comparative (about 70) and Temporal (about 57, only 31 questions) are hardest for every model.
- Models fail differently. Qwen3-8B answers 91% of questions but is wrong on 7.4%; Qwen2.5-32B says "could not find" on 19% and is wrong on 3.8%. 108 of 1,071 questions are answered well by no model.
- With plain chunks the right chunk is often missing from the top 5. The models then mostly say "could not find" (69 to 86%) instead of inventing an answer.

![What the models answered by retrieval: with the full answer in the top 5, 92% correct; with part of it, 52% correct and 31% partly; with none of it, 58% no answer and 24% wrong](images/answers_by_retrieval.png)

Retrieval decides most of the score: with the full answer in the top 5 the models are nearly always
right; with none of it they should say "could not find", and 58% of the answers do, but 24% are
wrong. Per model and chunk type:
[experiments/answering/retrieval_vs_answer/README.md](experiments/answering/retrieval_vs_answer/README.md).

**How the judge works.** The benchmark has no reference answers, only supporting facts. Claude Sonnet read
each question, its type, the supporting facts and the shuffled, anonymous answers, and gave every answer
`correct`, `partly`, `wrong` or `no_answer`. Our exact "could not find" sentence is `no_answer` without
asking the judge, and word-for-word identical answers reuse their label. It was run in 6 rounds (rounds 1
to 4 on 100 questions, round 5 on the other 971 questions for the first 48 sets, round 6 on all 1,071 for
the 36 sets of the three new models). Checks: a question judged twice gets the same label 93 to 96% of the
time, and 97% of earlier "correct" labels stayed correct. Intervals are bootstrap over questions (4,000 draws).

Limits: the judge is an LLM and no person checked its labels; 133 of the 89,964 answers hit the
600-token cap; the companies are fictional.

More tables (per format, per question type, winners by category, retrieval against answering, cost
against score): [experiments/answering/judge_answers/README.md](experiments/answering/judge_answers/README.md),
[step_by_step.md](experiments/answering/judge_answers/step_by_step.md) and the `*.json` files next to them.
The tables above come from `score_seven_models.py` (all 7 models, all 1,071 questions, judge rounds 1 to 6).
`score_answers.py` covers rounds 1 to 4 (the first 100 questions), and `winners_by_category.py` and
`extra_analysis.py` rounds 1 to 5 (the first four models). `tests/experiments/` re-runs each of them and
checks its output matches the committed file.

### Choosing the enrichment model

Four models on 50 sample chunks, scored by a blind reading (70%) and rule checks (30%):
Qwen2.5-32B-Instruct 94.2, Mistral-Small-3.2-24B 91.6, Qwen3-32B 91.0, Qwen2.5-7B 81.5. We chose
Qwen2.5-32B-Instruct. The reading scores were given by Claude, not a person, so the gaps among the top
three are small. Scripts, prompts and scores are in `experiments/enrichment/`
([evaluation/README.md](experiments/enrichment/evaluation/README.md)).

## Working in this repo

- **Rules first.** The chunking and enrichment rules are written in `docs/` next to the code. If a rule changes, change the document first, then the code and the tests.
- **Paths and settings** come from `default.yaml`, read through `src/config/config.py`. The key names are constants in `src/config/constants.py`; layers import them and do not write key strings. If you rename a key, change both places.
- **Code style.** Simple, plain Python with comments that say what each step does; small functions; no clever one-liners. Match the style of the nearby files.
- **Tests.** Each layer has its tests in `tests/<layer>/`. `pytest` must stay green (`pytest.ini` points at `tests/`). New behaviour gets a test.
- **Safe to rerun.** Runners, enrichment, retrieval reranking and answering are written so that a second run continues or skips finished work.
- **Do not commit** `input/` (the dataset, a separate clone), `.venv/`, `libraries/`, `output/indexes/`, `output/pipeline_run/`, `.env` (all git-ignored), or any credentials. The results (data, vectors, labels) are committed on purpose, so the experiments can be checked.
- **Hard-coded cluster paths.** The Slurm jobs in `src/enrichment/cluster/slurm/` and `src/answering/cluster/slurm/`, and the scripts they run (`src/enrichment/run_full.py`, the three scripts in `src/enrichment/steps/`, `src/answering/run_answer.py`), use paths of the Northeastern Explorer cluster (`~/answering`, `~/enrichment`, `/scratch`). Change them for your own cluster.
- **Commit messages** describe what was added and why, in one sentence.

## Known gaps and ideas

- `src/chunking/runner.py` has a `SAMPLE_FILES` switch left from the first trials. It is `None`, which means "everything"; leave it that way.
- HTML and PPTX documents of the benchmark are not parsed. Adding them means a parser, chunking rules, enrichment, embedding and a rerun of the grid.
- Not built from the original proposal: a classify/reasoning layer that searches step by step, and an app that answers new questions (the results site in `src/app/` shows the results and can re-judge them, but does not run retrieval or answering).
- A human check of a sample of the judge's labels is still missing.
- Ideas the results point to: use Qwen3-8B or Qwen3-30B-A3B as the default answering model (a 32B in FP8 if needed); skip enrichment unless a 24-32B model is used (it gains about +0.3 to +1.0 there and nothing with the 8B); try a different parser or clean-up for PDF layout noise; look at the Comparative and Temporal questions, which every model finds hardest; tune the hybrid search weights.
