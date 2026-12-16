# RETRIEVE-YOUR-DOCUMENT

A retrieval-augmented generation (RAG) system that answers questions from company documents, with
the passages it used as sources, or with "I could not find the answer in the provided documents."

It is a CS 5130 project (Northeastern University, Fall 2026) by Khan Ahmed and Arunachalam Thyagarajan.
It runs on the **RAG-Multi-Corpus** benchmark: five fictional companies (Aventro Motors, Cendara
University, CloudWay-24, Velvera Technologies, ZX Bank), their documents in Markdown, DOCX and PDF,
and 1,071 benchmark questions. The dataset is described in [input/README.md](input/README.md).

The project is a **controlled experiment**. Every layer has a few options, and the full grid is built
and scored, so we can say which choice changes the answers and by how much:

- 4 document sources: Markdown, DOCX, PDF parsed with PyMuPDF, PDF parsed with Docling
- 3 chunk types: plain, plain with the heading path, and enriched (path + summary + questions + keywords)
- 7 answering models: Qwen3-32B, Qwen3-32B-FP8, Qwen3-30B-A3B, Qwen3-8B, Mistral-Small-3.2-24B, Qwen2.5-32B, Qwen2.5-7B
- = 84 answer sets, each answering all 1,071 questions (89,964 answers), every one scored by an LLM judge

**Main findings** (details in [Results](#results)):

1. The heading path in front of each chunk is the big win: about **+26 points** (out of 100) for every model and format.
2. LLM enrichment on top of the path adds only about +0.3 points, for an extra LLM pass over every chunk.
3. A newer model generation beats a bigger model: Qwen3-8B scores 8.2 points above Qwen2.5-7B, but Qwen3-32B scores the same as Qwen3-8B. The four Qwen3 models tie at about 78.
4. The document format matters little (spread 3.6 points); the chunk type matters most (26.0), then the model (8.3).

## Where we are

| # | Layer | Folder | What it does | Output | Status |
|---|---|---|---|---|---|
| 1 | Ingestion | `ingestion/` | Registers every dataset file with an id (SHA-256 of its bytes) and a normalized name; rejects bad files | `output/registry/` | Done |
| 2 | Parsing | `parsing/` | Turns each file into typed blocks (paragraph, list, table...) nested by heading. Markdown, DOCX, PDF (PyMuPDF), PDF (Docling) | `output/parsed/` | Done (no HTML or PPTX) |
| 3 | Chunking | `chunking/` | Merges blocks into chunks by fixed rules; each chunk keeps its heading path and its location | `output/chunks/` | Done |
| 4 | Enrichment | `enrichment/` | Adds a summary, questions, keywords and related words to every chunk, using Qwen2.5-32B-Instruct (GPU job) | `output/enriched_chunks/` | Done |
| 5 | Embedding | `embedding/` | BGE-M3 vectors for each chunk variant (plain, with path, summary and questions) | `output/embeddings/` | Done |
| 6 | Indexing | `indexing/` | Loads the vectors into Chroma (plain, with path) and Qdrant (enriched: 2 dense vectors + a BM25 keyword index) | `output/indexes/` (git-ignored) | Done |
| 7 | Retrieval | `retrieval/` | Top 5 chunks per question, searched inside the question's own company; enriched chunks are searched three ways, fused with RRF, and reranked | `output/retrieval/` | Done |
| 8 | Answering | `answering/` | A model reads the question and its 5 chunks and answers with sources (vLLM GPU job) | `output/answers/` | Done (7 models) |
| 9 | Evaluation | `experiments/` | LLM-judge labels for the answers, scores with 95% intervals, comparisons | `experiments/answering/judge_answers/` | Done |

Not built: parsers for HTML and PPTX, a step-by-step reasoning layer, a user-facing app or CLI, and a human check of the judge. See [Known gaps](#known-gaps-and-ideas).

Numbers: 234 Markdown documents (2,916 chunks), 236 DOCX (2,898), 236 PDFs parsed with PyMuPDF (3,174)
and with Docling (2,996). 11,984 chunks in all, every one enriched.

## How the pipeline fits together

```
dataset files ──1 ingest──▶ registry ──2 parse──▶ typed blocks by heading ──3 chunk──▶ chunks
                                                                                         │
   4 enrich (GPU, Qwen2.5-32B): summary, questions, keywords, related words ◀────────────┤
                                                                                         ▼
   5 embed, 6 index    ──▶ Chroma (plain, with-path)      Qdrant (enriched: 2 dense vectors + BM25 keywords)
                                    │                                        │
   7 retrieve (company filter)      │ top 5                                  │ top 50 by RRF ──▶ reranker ──▶ top 5
                                    └──────────────────┬─────────────────────┘
                                                       ▼
   8 answer (GPU, vLLM): question + 5 chunks ──▶ cited answer or "could not find"
                                                       ▼
   9 judge (Claude Sonnet): correct / partly / wrong / no_answer ──▶ scores, intervals, comparisons
```

Key design choices:

- **One layer = one folder** in `src/<layer>/`, with its tests in `tests/<layer>/`; docs, Slurm files and logs sit in a folder of the layer's name at the top. A layer reads the output of the one before it, so each can run alone.
- **One parsed block = one chunk.** A list or a table stays whole. Every chunk carries `path`, the chain of parent headings, as its own field.
- **The company filter.** The benchmark names the company of each question, so retrieval only searches that company's chunks. Every file in `output/retrieval/` is made this way. (The answer files still carry the old run name, e.g. `plain_chunks_filtered_answers.json`. The older runs without the filter were removed and are in git history at `581fda5`.)
- **Three chunk types** ("variants"), embedded with BGE-M3 (1,024 numbers per chunk):
  - `plain`: the chunk text only
  - `with_path`: the heading path, then the text
  - `enriched`: path + text + summary + questions + keywords + related words. In Qdrant it has a text vector, a summary+questions vector and a BM25 keyword index; the three searches are merged with reciprocal rank fusion (RRF) into a top 50, and the `BAAI/bge-reranker-v2-m3` cross-encoder picks the best 5.
- **Answer prompt.** The model may use only the 5 passages, must cite them as `(Sources: [1], [3])`, and must reply with exactly `I could not find the answer in the provided documents.` if the passages do not hold the answer. Answers are capped at 600 new tokens (`MAX_NEW_TOKENS`).

## See the results (one command)

Every layer's results are committed, so nothing has to be run again. One command starts a small
local website with the results, in six pages: an overview (which choice moves the score most, the main
findings), chunk types (how often each chunk type's top 5 held every fact, and what the answers scored
for complete, partial and missing retrieval), beyond retrieval (where the model still matters when
every fact was retrieved, with worked examples), models, the judge (its checks and any fresh runs),
and the method.

On a new machine, clone the repo and start the site from its folder. Docker must be installed and
running (on a Mac or Windows, open Docker Desktop first):

```bash
git clone https://github.com/khanbilal-devop/RETRIEVE-YOUR-DOCUMENT.git
cd RETRIEVE-YOUR-DOCUMENT
docker compose up --build                      # then open http://localhost:8000
```

Without Docker, from the same folder: `python -m src.app` (on a Mac or Linux usually
`python3 -m src.app`), same site, same address; if port 8000 is taken, add `--port 8001`. Any Python
3.9 or newer works and nothing has to be installed, as the site uses only Python's standard library.
Every file it reads is committed, so the clone is all it needs (the list is in
[src/app/docs/app.md](src/app/docs/app.md)). The Setup section below is only for running the layers again.

The same command can first judge the committed answers again with a judge model you pick, on a
fixed sample of questions, and show that run next to the published judge (on the Judge page):

```bash
docker compose run --rm --service-ports app --fresh-judge claude-sonnet-5-5 --questions 100
python -m src.app --fresh-judge ollama:qwen3:8b --questions 50        # without Docker, a local Ollama model
python -m src.app --list-judges                                     # the judge models you can pick
```

A Claude judge needs `ANTHROPIC_API_KEY` (or, without Docker, `ant auth login`) and costs API money;
without Docker it also needs `pip install -r requirements-app.txt`. An Ollama judge needs Ollama
running with that model pulled. A fresh run is saved in `output/judge_runs/<judge>/` after every
question, so a stopped run carries on where it stopped.
Details: [src/app/docs/app.md](src/app/docs/app.md).

## Folders

```
README.md  default.yaml  requirements.txt  pytest.ini
Dockerfile  docker-compose.yml  .dockerignore  requirements-app.txt   the one-command results site
src/               all the code, one folder per layer (src/<layer>/)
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
  app/             the results site: published.py (reads the results), retrieval_answers.py (answers by retrieval verdict), gaps.py (paired differences),
                   judge.py (fresh judge run), layout.py and charts.py (page frame, SVG charts), pages/ (one module per page), server.py, docs/app.md
tests/             one test folder per layer (tests/<layer>/), listed in pytest.ini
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
experiments/
  enrichment/      how we picked the enrichment model (4 models, 50 chunks)
  retrieval/       our retrieval next to the benchmark authors' (100 questions)
  answering/       the judge: prompts, batches, labels, scores; also the first answer runs
presentation/      the 10-slide deck (retrieve_your_document.pptx; the folder is git-ignored, the file was force-added)
```

`<format>` under `output/answers/` is `md`, `docx`, `pdf_pymupdf` or `pdf_docling`.

## Setup

To only see the results, skip this section: [See the results](#see-the-results-one-command) needs
nothing but the clone. This setup is for running the layers again.

You need Python 3.12 and (for the laptop steps) Docker. Embedding and reranking are faster on a GPU
but run on a laptop. Enrichment and answering need a big GPU and were run on a Slurm cluster.

```bash
git clone https://github.com/khanbilal-devop/RETRIEVE-YOUR-DOCUMENT.git
cd RETRIEVE-YOUR-DOCUMENT
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# The dataset is its own git repo and is git-ignored here. Clone it into input/:
git clone https://github.com/udayallu/RAG-Multi-Corpus.git input
# its documents are then in input/datasets and the questions in input/datasets/evaluation_queries.csv
```

The BGE-M3 and reranker models download from Hugging Face on first use into `libraries/embedding_models/` (git-ignored).

All results are already in the repo (chunks, enriched chunks, vectors, retrieval files, answers,
judge labels), so you can read and analyse them without running any layer.

## Run it

Everything is run from the repo root with `python -m`. Paths come from `default.yaml`.

```bash
pytest                                         # 945 tests (two marked as known failures), about a minute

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

### Choosing the enrichment model

Four models on 50 sample chunks, scored by a blind reading (70%) and rule checks (30%):
Qwen2.5-32B-Instruct 94.2, Mistral-Small-3.2-24B 91.6, Qwen3-32B 91.0, Qwen2.5-7B 81.5. We chose
Qwen2.5-32B-Instruct. The reading scores were given by Claude, not a person, so the gaps among the top
three are small. Scripts, prompts and a size-versus-quality chart are in `experiments/enrichment/`
([evaluation/README.md](experiments/enrichment/evaluation/README.md)).

## Working in this repo

- **Rules first.** The chunking and enrichment rules are written in `docs/` next to the code. If a rule changes, change the document first, then the code and the tests.
- **Paths and settings** come from `default.yaml`, read through `src/config/config.py`. The key names are constants in `src/config/constants.py`; layers import them and do not write key strings. If you rename a key, change both places.
- **Code style.** Simple, plain Python with comments that say what each step does; small functions; no clever one-liners. Match the style of the nearby files.
- **Tests.** Each layer has its tests in `tests/<layer>/`. `pytest` must stay green (`pytest.ini` points at `tests/`). New behaviour gets a test.
- **Safe to rerun.** Runners, enrichment, retrieval reranking and answering are written so that a second run continues or skips finished work.
- **Do not commit** `input/` (the dataset, a separate clone), `.venv/`, `libraries/`, `output/indexes/` (all git-ignored), or any credentials. The results (data, vectors, labels) are committed on purpose, so the experiments can be checked.
- **Hard-coded cluster paths.** `src/enrichment/cluster/slurm`, `src/answering/cluster/slurm` and the two cluster scripts use paths of the Northeastern Explorer cluster (`~/answering`, `~/enrichment`, `/scratch`). Change them for your own cluster.
- **Commit messages** describe what was added and why, in one sentence.

## Known gaps and ideas

- `experiments/answering/judge_answers/score_seven_models.py` scores all 7 models on all 1,071 questions from the labels of rounds 1 to 6 (output: `seven_models_output.txt`, `seven_models.json`). `score_answers.py`, `extra_analysis.py` and `winners_by_category.py` cover rounds 1 to 5 (the first four models only). All of them find their files from where they are, and `tests/experiments/` re-runs them and checks the output matches the committed files.
- `src/parsing/md/md_runner.py` and `src/chunking/runner.py` have a `SAMPLE_FILES` switch for trials. It is `None`, which means "everything"; leave it that way.
- HTML and PPTX documents of the benchmark are not parsed. Adding them means a parser, chunking rules, enrichment, embedding and a rerun of the grid.
- Not built from the original proposal: a classify/reasoning layer that searches step by step, and an app that answers new questions (the results site in `src/app/` shows the results and can re-judge them, but does not run retrieval or answering).
- A human check of a sample of the judge's labels is still missing.
- Ideas the results point to: use Qwen3-8B or Qwen3-30B-A3B as the default answering model (a 32B in FP8 if needed); skip enrichment unless a 24-32B model is used (it gains about +0.3 to +1.0 there and nothing with the 8B); try a different parser or clean-up for PDF layout noise; look at the Comparative and Temporal questions, which every model finds hardest; tune the hybrid search weights.
- `experiments/answering/first_runs/` holds the first answer runs, kept as they were; `output/answers/` is the complete, final matrix.
