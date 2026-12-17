# Notes for AI coding assistants

Read [README.md](README.md) first. It describes the whole project: the 9 layers, setup, run commands,
data formats and results. This file is the short list of rules to follow when you change things,
and the steps to follow when someone asks you to run the project for them.

## What this project is

A RAG system over the RAG-Multi-Corpus benchmark (5 fictional companies, 1,071 questions), built as a
controlled experiment: 4 document sources x 3 chunk types x 7 answering models = 84 answer sets, each
scored by an LLM judge. The point is to measure which choice changes the answers, so keep every
layer's output comparable across sources, chunk types and models.

## Running it for someone

Every result is committed, so showing them needs no model and no key. From the repository folder,
in this order; stop at the first step that fails and tell the user what its message says.

1. **Tools.** Docker running (`docker info`) or Python 3.9 or newer (`python3 --version`); either is
   enough for the site, Docker is needed for the whole pipeline.
2. **Which run.** `docker compose up --build` runs the **whole pipeline** (every layer again from the
   benchmark, into `output/pipeline_run/`, compared with the published files) and the site beside it;
   the run is on http://localhost:8000/pipeline. A full run takes hours on a CPU and downloads about
   5 GB of models: say so, and offer a short run (`PIPELINE_SOURCES=md` and `PIPELINE_QUESTIONS=100`
   in `.env`, or `--sources md --questions 100` without Docker). Layers 4 and 8 (GPU) are never run:
   the pipeline uses their committed results and says why. For **only the published results** (no
   build of the full image), `docker compose up --build app`, or `python3 -m src.app` without Docker.
   Before Docker, check the port with `python3 -m src.app --check-port`; if it is taken, the message
   names the fixes (stop that program, or `APP_PORT=8003 docker compose up --build` / `--port 8003`).
   A page that loads at localhost:8000 does not prove Docker serves it: `docker compose ps` does.
3. **A fresh judge run**, only when the user asks for one. Ask which judge
   (`python3 -m src.app --list-judges`) and how many questions (100 by default; `all` is 1,071).
   - **The settings file.** If there is no `.env` yet, `cp .env.example .env` and fill in
     `JUDGE_MODEL` (and `JUDGE_QUESTIONS`): it holds no key yet. If `.env` already exists, do not
     open it, as it may hold a key: give the model and the number on the command line instead
     (`--fresh-judge <model> --questions <N>`), which win over `.env`.
   - **Claude judge: the key.** Ask the user to open `.env` in their editor and fill in
     `ANTHROPIC_API_KEY=` themselves. Never ask for the key in the chat, never show `.env` (no `cat`;
     `grep -c '^ANTHROPIC_API_KEY=.' .env` says 1 when it is filled in, without the value), never
     commit it, and never put a key in `.env.example` or any other file. Without Docker, run
     `pip install -r requirements-app.txt` first; the user may run `ant auth login` instead of a key.
     It costs API money: say so, and start with `--questions 5`.
   - **Ollama judge.** `ollama list` shows the pulled models; ask before `ollama pull <model>` (it can
     be several GB). Leave `OLLAMA_HOST` empty for Ollama on the same machine. With Docker on Linux,
     Ollama must be started with `OLLAMA_HOST=0.0.0.0 ollama serve`.
   - **Run it:** `docker compose run --build --rm --service-ports app --fresh-judge`, or
     `python3 -m src.app --fresh-judge` without Docker (`--no-serve` judges without starting the site).
4. **Check it.** The run prints one line per question (without Docker, first the names of the
   settings it took from `.env`, never their values), then `Scores written to
   output/judge_runs/<judge>/scores.json`; the run is on the site's `/judge` page. A stopped run carries on when the same command runs again. Do not commit `output/judge_runs/`
   unless the user asks. A pipeline run ends with `report: .../report.json` and exit code 0 (1 names
   the failed step and its log in `output/pipeline_run/logs/`); `docker compose ps -a` shows the
   pipeline container's exit code. Never commit `output/pipeline_run/` (it is git-ignored).

## Layout in one glance

- One folder per layer under `src/`: `config/`, `ingestion/`, `parsing/`, `chunking/`, `enrichment/`, `embedding/`, `indexing/`,
  `retrieval/`, `answering/`. The code of layer X is in `src/X/` and its tests in `tests/X/`; each layer keeps its docs in `src/X/docs/`, and enrichment and answering keep their Slurm jobs in `src/X/cluster/`. A layer reads the output of the layer before it.
- Generated data is committed on purpose: layers 1 to 8 write to `output/` (registry, parsed,
  chunks, enriched_chunks, embeddings, indexes, retrieval, answers); only layer 6's vector stores in `output/indexes/` are git-ignored (Chroma's database is over GitHub's 100 MB file limit).
  The downloaded models (BGE-M3, the reranker, BM25) are in `libraries/embedding_models/`, git-ignored. `input/` is a
  separate clone of the benchmark and is git-ignored: never add or edit it.
- `experiments/` holds the trials and the judge (prompts, batches, labels, scores). `presentation/` is the deck.
- `src/` is a Python package: every folder in it that holds `.py` files has an `__init__.py` (a new
  folder needs one too). `tests/test_package.py` checks that, and runs the README's "Use the code from
  Python" examples and checks what they print: if you change one of those functions or the examples, keep the two in step.
- `src/pipeline/` is the single command that runs every layer in order (`python -m src.pipeline`, or
  `docker compose up --build`). It calls each layer's own runner as a process with `RUN_OUTPUT_DIR`
  set, so every `output/` path points into `output/pipeline_run/`; never point it at a published folder.
- Settings and paths come from `default.yaml`, read with `src/config/config.py`. The key names are
  constants in `src/config/constants.py`: import them, do not write key strings. If you rename a key, change both.
  `RUN_OUTPUT_DIR` (output folder), `QUESTION_LIMIT` (retrieval), `CHROMA_HOST`/`CHROMA_PORT` and
  `QDRANT_URL` (the stores) are read from the environment.
- **Library versions are pinned**: `requirements.txt` (the direct libraries, `==`) and `requirements.lock`
  (every library; the Docker image installs it). Change a version in `requirements.txt` first, then
  make the lock again (the command is in its header). The two models are pinned to a commit
  (`MODEL_REVISION` in `src/embedding/embed_chunks.py`, `RERANKER_REVISION` in `src/retrieval/enriched/rerank_top5.py`).

## Folder map (layers reviewed so far)

Each layer below has been reviewed and refactored. Layers 1 to 6 have one runner each; retrieval has
one module per chunk type; answering is one GPU script; evaluation is a set of scoring scripts in `experiments/`.

| # | Layer | Code | Tests | Run (from the repo root) | Output |
|---|---|---|---|---|---|
| - | Config | `src/config/` | `tests/config/` | - (read by every layer) | settings in `default.yaml` |
| 1 | Ingestion | `src/ingestion/` | `tests/ingestion/` | `python -m src.ingestion.runner` | `output/registry/` |
| 2 | Parsing | `src/parsing/` (`md/`, `docx/`, `pdf/`, `common.py`) | `tests/parsing/` | `python -m src.parsing.runner [--source md\|docx\|pdf_pymupdf\|pdf_docling]` | `output/parsed/` |
| 3 | Chunking | `src/chunking/`, rules in `src/chunking/docs/` | `tests/chunking/` | `python -m src.chunking.runner` | `output/chunks/` |
| 4 | Enrichment | `src/enrichment/`: `run_full.py`, `steps/` (the 3 prompts), `cluster/` (Slurm jobs, logs), `docs/` (rules) | `tests/enrichment/` | GPU only: `src/enrichment/cluster/slurm/run_full.sbatch` on the Slurm cluster | `output/enriched_chunks/` |
| 5 | Embedding | `src/embedding/` | `tests/embedding/` | `python -m src.embedding.runner [--source] [--variant]` | `output/embeddings/<variant>/<md\|docx\|pymupdf\|docling>/` |
| 6 | Indexing | `src/indexing/` (`load_chroma.py`, `load_qdrant.py`) | `tests/indexing/` | start Chroma and Qdrant, then `python -m src.indexing.runner [--store chroma\|qdrant] [--source]` | 12 collections in `output/indexes/chroma_db/` and `output/indexes/qdrant_storage/` (git-ignored, rebuilt from the vectors) |
| 7 | Retrieval | `src/retrieval/`: `plain/`, `with_path/` (Chroma), `enriched/` (Qdrant: `retrieve_top50.py`, then `rerank_top5.py`), `common.py` (questions, company fix, Chroma search, `retrieval_file`) | `tests/retrieval/` | start the store, then `python -m src.retrieval.<plain\|with_path>.retrieve_top5 [collection]` or `python -m src.retrieval.enriched.retrieve_top50` then `.rerank_top5` | `output/retrieval/<md\|docx\|pymupdf\|docling>/`: `plain_chunks_top5.json`, `chunks_with_path_top5.json`, `enriched_chunks_top50.json`, `enriched_chunks_reranked_top5.json` |
| 8 | Answering | `src/answering/`: `run_answer.py`, `cluster/slurm/answer.sbatch` | `tests/answering/` | GPU only: upload `run_answer.py` and a retrieval file, then `sbatch --export=ALL,MODEL_PATH=<model>,INPUT_FILE=<file> answer.sbatch` on the Slurm cluster | `output/answers/<md\|docx\|pdf_pymupdf\|pdf_docling>/<model>/<collection>_answers.json` (the 84 published sets; do not overwrite) |
| - | Results site | `src/app/`: `published.py` (reads the committed results, among them `experiments/answering/retrieval_vs_answer/results.json`), `gaps.py` (paired differences), `judge.py` (fresh judge run), `settings.py` (reads `.env`), `port_check.py` (is the port free?), `layout.py`, `charts.py` (SVG), `pages/` (one module per page), `server.py`; `Dockerfile`, `docker-compose.yml`, `.env.example` | `tests/app/` | `docker compose up --build` or `python -m src.app [--fresh-judge [<model>]] [--questions N\|all]` (judge settings in `.env`) | http://localhost:8000 (7 pages); fresh runs in `output/judge_runs/<judge>/` |
| 9 | Evaluation | `experiments/`: `enrichment/`, `retrieval/`, `answering/` (judge in `answering/judge_answers/`, answers by retrieval verdict in `answering/retrieval_vs_answer/`) | `tests/experiments/` | `python experiments/<...>/<script>.py` (list in `experiments/README.md`); judging itself is done by hand with an LLM | the `*.json` scores next to each script (committed; the tests re-run them, and the batch makers, on a copy and check they match) |
| - | Pipeline | `src/pipeline/`: `__main__.py` (options, run-folder guard, the step loop), `steps.py` (each step; why layers 4 and 8 are not run), `sources.py`, `prepare.py` (benchmark and models at pinned versions), `compare.py` (a run against the published files), `evaluation.py` (scoring scripts on a copy), `report.py` | `tests/pipeline/` | `docker compose up --build`, or `python -m src.pipeline [--sources md,...] [--questions N] [--judge <model>] [--restart]` | `output/pipeline_run/` (git-ignored): each layer's output, `logs/`, `report.json` (shown on the site's /pipeline page) |

Each of these layers explains its process and its files in its own `docs/` folder:
`src/ingestion/docs/ingestion.md`, `src/parsing/docs/parsing.md`, `src/chunking/docs/chunking.md`
(and the rules in `rules_for_chunking.md`), `src/enrichment/docs/rules_for_enrichment.md`,
`src/embedding/docs/embedding.md`, `src/indexing/docs/indexing.md` (the 12 collections and what each record holds)
`src/retrieval/docs/retrieval.md` (the company filter, how each chunk type is searched, the output files)
`src/answering/docs/answering.md` (the prompt, the 7 models, the cluster steps, the answer record)
and `src/app/docs/app.md` (the results site: its pages and design choices, the fresh judge run, Docker)
and `src/pipeline/docs/pipeline.md` (the single pipeline command: its steps, options, and what it cannot run).
Read the one for a layer before changing it.

What every reviewed runner does the same way:
- It skips finished work or rebuilds it the same way, so a second run is safe.
- Bad input gives a message that names the file and the fault; it does not end in a raw traceback.
- One failing source does not stop the others; the exit code is 1 if anything failed.
- Each layer has tests for the normal case, for bad input (negative tests), and against the
  committed data (`test_*_on_real_data.py`), which skip when the data is not there.

Retrieval is the exception to the first point: only the reranker continues where it stopped. The
other retrieval modules search again and overwrite their file in `output/retrieval/`, and those files
are the inputs of the published answers (rule 6), so do not re-run them without being asked. Its
tests run every step with in-memory Chroma and Qdrant and stand-in models, so they need no server.

Every source is handled the same way in every layer: `md`, `docx`, `pdf/pymupdf`, `pdf/docling`
(in `output/embeddings/` the PDF folders are `pymupdf` and `docling`).

## Rules

1. **Rules before code.** The chunking and enrichment rules are in `src/chunking/docs/rules_for_chunking.md`
   and `src/enrichment/docs/rules_for_enrichment.md`. If a rule changes, change the document first, then the code and tests.
2. **Code style.** Simple, plain Python with a short comment on each step. Small functions, clear names,
   no clever one-liners. Copy the style of the nearby files.
3. **Tests.** `pytest` must stay green (1,192 tests (two marked as known failures), about a minute and a half, run from the repo root). Add a
   test for new behaviour, and one for bad input. Put tests in `tests/<layer>/`; `pytest.ini` already points at `tests/`.
   `pytest --cov` reports the code coverage (99%; settings in `.coveragerc`, which also counts the scripts the tests run as programs).
4. **Run from the repo root** with `python -m <module>`, for example `python -m src.chunking.runner`. Use the project's `.venv` (Python 3.12).
5. **Keep runs safe to repeat.** Runners skip or continue finished work. Do not change that, and do not overwrite finished results without being asked.
6. **Do not change published results quietly.** The files in `output/answers/`, `output/retrieval/` and the
   judge's `round*/labels_*.json` are the evidence behind the README tables. If you add a new run, add
   it next to the old ones and say what changed.
7. **Do not commit** `.venv/`, `libraries/`, `output/indexes/`, `output/pipeline_run/`, `input/`,
   `node_modules/`, `.env`, or any key or credential.
8. **GPU steps run on a Slurm cluster** (enrichment and answering, with vLLM). You cannot run them locally.
   The cluster files use that cluster's own paths: enrichment's in `src/enrichment/cluster/`,
   answering's in `src/answering/cluster/slurm/` with `src/answering/run_answer.py`.
9. **Judge numbers.** Scores are out of 100 (correct + 0.5 x partly). Quote a difference with its 95%
   interval, and call it a tie when the interval holds 0. The judge is an LLM and no person has checked it.
10. **Commits.** One sentence that says what was added and why. Do not commit unless asked.

## Where to look for what

| Question | Look at |
|---|---|
| How do I show the results, or judge them again? | "Running it for someone" above, and the first section of README.md |
| How do I run layer N? | the "Run it" section of README.md |
| What does a chunk or an answer record look like? | the "Data formats" section of README.md |
| Why did we pick this design? | `experiments/README.md` (an index; each experiment folder has its own README) and `experiments/answering/judge_answers/step_by_step.md` |
| What is not built yet? | the "Known gaps and ideas" section of README.md |
