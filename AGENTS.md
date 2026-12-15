# Notes for AI coding assistants

Read [README.md](README.md) first. It describes the whole project: the 9 layers, setup, run commands,
data formats and results. This file is only the short list of rules to follow when you change things.

## What this project is

A RAG system over the RAG-Multi-Corpus benchmark (5 fictional companies, 1,071 questions), built as a
controlled experiment: 4 document sources x 3 chunk types x 7 answering models = 84 answer sets, each
scored by an LLM judge. The point is to measure which choice changes the answers, so keep every
layer's output comparable across sources, chunk types and models.

## Layout in one glance

- One folder per layer under `src/`: `config/`, `ingestion/`, `parsing/`, `chunking/`, `enrichment/`, `embedding/`, `indexing/`,
  `retrieval/`, `answering/`. The code of layer X is in `src/X/` and its tests in `tests/X/`; a folder X at the top holds only its Slurm files, logs or data (chunking keeps its docs in `src/chunking/docs/`; enrichment keeps its docs, Slurm jobs and logs in `src/enrichment/`). A layer reads the output of the layer before it.
- Generated data is under `data/` and is committed on purpose. `input/` is a separate clone of
  the benchmark and is git-ignored: never add or edit it.
- `experiments/` holds the trials and the judge (prompts, batches, labels, scores). `presentation/` is the deck.
- Settings and paths come from `default.yaml`, read with `src/config/config.py`. The key names are
  constants in `src/config/constants.py`: import them, do not write key strings. If you rename a key, change both.

## Rules

1. **Rules before code.** The chunking and enrichment rules are in `src/chunking/docs/rules_for_chunking.md`
   and `src/enrichment/docs/rules_for_enrichment.md`. If a rule changes, change the document first, then the code and tests.
2. **Code style.** Simple, plain Python with a short comment on each step. Small functions, clear names,
   no clever one-liners. Copy the style of the nearby files.
3. **Tests.** `pytest` must stay green (531 tests (two marked as known failures), about 30 seconds, run from the repo root). Add a
   test for new behaviour. Put tests in `tests/<layer>/`; `pytest.ini` already points at `tests/`.
4. **Run from the repo root** with `python -m <module>`, for example `python -m src.chunking.runner`. Use the project's `.venv` (Python 3.12).
5. **Keep runs safe to repeat.** Runners skip or continue finished work. Do not change that, and do not overwrite finished results without being asked.
6. **Do not change published results quietly.** The files in `data/answers/`, `data/retrieval/` and the
   judge's `round*/labels_*.json` are the evidence behind the README tables. If you add a new run, add
   it next to the old ones and say what changed.
7. **Do not commit** `.venv/`, `models/`, `data/chroma_db/`, `data/qdrant_storage/`, `input/`,
   `node_modules/`, or any key or credential.
8. **GPU steps run on a Slurm cluster** (enrichment and answering, with vLLM). You cannot run them locally.
   The `.sbatch` files and the two `run_*.py` cluster scripts use that cluster's own paths.
9. **Judge numbers.** Scores are out of 100 (correct + 0.5 x partly). Quote a difference with its 95%
   interval, and call it a tie when the interval holds 0. The judge is an LLM and no person has checked it.
10. **Commits.** One sentence that says what was added and why. Do not commit unless asked.

## Where to look for what

| Question | Look at |
|---|---|
| How do I run layer N? | the "Run it" section of README.md |
| What does a chunk or an answer record look like? | the "Data formats" section of README.md |
| Why did we pick this design? | `experiments/` (each folder has a README) and `experiments/answering/judge_answers/step_by_step.md` |
| What is not built yet? | the "Known gaps and ideas" section of README.md |
