# RETRIEVE-YOUR-DOCUMENT

A retrieval-augmented generation (RAG) system that answers questions from company documents.
It is built on the **RAG-Multi-Corpus** dataset: five fictional companies (Aventro Motors,
Cendara University, CloudWay-24, Velvera Technologies, ZX Bank) with documents in several formats.
The dataset is described in [data/dataset/README.md](data/dataset/README.md).

The project is built one layer at a time. Each layer reads the output of the one before it.

## Where we are

| # | Layer | Folder | What it does | Output | Status |
|---|---|---|---|---|---|
| 1 | Ingestion | `ingestion/` | Registers every dataset file with an id (SHA-256 of its bytes) and a normalized name; rejects bad files | `data/registry/` | Done |
| 2 | Parsing | `parsing/` | Turns each Markdown file into typed blocks (paragraph, list, table...) nested by heading | `data/parsed/` | Done (Markdown only) |
| 3 | Chunking | `chunking/` | Merges blocks into chunks by fixed rules; each chunk keeps its heading path and line location | `data/chunks/` | Done |
| 4 | Enrichment | `enrichment/` | Adds a summary, questions, keywords and related words to every chunk, using Qwen2.5-32B-Instruct | `data/enriched_chunks/` | Done |
| 5 | Embeddings and search | not started | Turn chunks and questions into vectors and retrieve the closest chunks | | In progress (design) |

Numbers so far: 234 Markdown documents, 2,916 chunks, all enriched.

The rules of each layer are written down next to its code, and the code follows them:

- Chunking: [chunking/docs/rules_for_chunking.md](chunking/docs/rules_for_chunking.md)
- Enrichment: [enrichment/docs/rules_for_enrichment.md](enrichment/docs/rules_for_enrichment.md)

## Folders

```
config/            shared settings code; paths come from default.yaml
ingestion/  parsing/  chunking/  enrichment/     one folder per layer (src/, tests/, docs/)
data/
  dataset/         the RAG-Multi-Corpus files and the question set
  registry/        layer 1 output, one registry per company and format
  parsed/          layer 2 output, one JSON file per document
  chunks/          layer 3 output, one JSON file of chunks per document
  enriched_chunks/ layer 4 output: the chunks plus their "enrichment" block
experiments/       trials that led to the choices above (see below)
```

## Run it

Layers 1 to 3 run on a laptop. Paths are set in `default.yaml`.

```bash
pip install -r requirements.txt
python -m ingestion.src.runner     # layer 1
python -m parsing.src.runner       # layer 2
python -m chunking.src.runner      # layer 3
pytest                             # tests for all layers
```

Layer 4 needs a GPU, so it ran as a Slurm job on the Northeastern Explorer cluster:
`enrichment/slurm/run_full.sbatch` runs `enrichment/src/run_full.py` with vLLM. It took about
12 minutes on one H200. The finished results are already in `data/enriched_chunks/`, with the job
logs in `enrichment/logs/`. The paths inside those two files are the cluster's own.

## Choosing the enrichment model

We tried four models on 50 sample chunks and scored them with a blind reading (70%) and
rule checks (30%):

| Model | Final score |
|---|---|
| Qwen2.5-32B-Instruct | 94.2 |
| Mistral-Small-3.2-24B-Instruct | 91.6 |
| Qwen3-32B | 91.0 |
| Qwen2.5-7B-Instruct | 81.5 |

We chose Qwen2.5-32B-Instruct. The reading scores were given by Claude, not by a person, so
the gaps among the top three are small. The scripts, prompts, scores and a size-versus-quality
chart are in `experiments/enrichment/`.

## What is next

Embed the chunks with BGE-M3, store the vectors in a vector database (Chroma first), then
retrieve the closest chunks for a question and build the answer from them.
