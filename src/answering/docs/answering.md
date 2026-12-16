# Layer 8: answering

Answering gives a model one question and the 5 chunks retrieval found for it, and asks it to answer
from those chunks only. Every answer set uses the same prompt and the same settings; only the
retrieval file (source × chunk type) and the model change. That is what lets the judge (layer 9)
compare them.

- **Input:** one retrieval file, `output/retrieval/<md|docx|pymupdf|docling>/<chunk type>_top5.json`.
- **Output:** `<model>/<collection>_answers.json` and a `run_log.jsonl` line per job. The 84
  finished sets are committed in `output/answers/<md|docx|pdf_pymupdf|pdf_docling>/<model>/`.
- **Models:** 7, each run with vLLM on one H200 of Northeastern's Explorer cluster (section 4).
- **Run:** GPU only: `src/answering/cluster/slurm/answer.sbatch` on the Slurm cluster (section 5).

---

## 1. Where it sits in the project

```
output/retrieval/  ──8 answer (GPU)──▶  output/answers/  ──9 judge──▶  experiments/answering/judge_answers/
```

```
src/answering/
  run_answer.py           the job: read the retrieval file, check it, ask the model, save in batches, log
  cluster/slurm/
    answer.sbatch         the Slurm job: checks the GPU, waits for the input file, runs run_answer.py
  docs/                   this file
tests/answering/
  test_run_answer.py          the prompt, the answer record, full jobs with a fake vLLM, resuming, the model
                              settings, every bad input and write error, and the committed retrieval files as input
  test_answer_sbatch.py       the Slurm job's early checks, run with bash (no cluster or GPU needed)
  test_answers_on_real_data.py  the 84 committed answer sets against their retrieval files (skips if not there)
output/answers/
  <md|docx|pdf_pymupdf|pdf_docling>/<model>/   12 collections' answers per model, and run_log.jsonl
```

## 2. The prompt

The rules (the system message) are the same for every question:

- use only the passages, no outside knowledge, no guessing;
- if the passages do not hold the answer, reply with exactly *"I could not find the answer in the
  provided documents."* (one fixed sentence, so a refusal can be counted);
- if they answer only part, give that part and say what is missing;
- answer in plain words, usually 1 to 4 sentences, or a short list for steps;
- keep names, numbers, dates and prices exactly as written;
- ignore passages that repeat or do not help;
- end with the passages used: `(Sources: [1], [3])`.

The user message is the question, then the 5 passages in rank order. Each passage starts with where
it comes from, so the model can tell documents apart:

```
Question: How do I reset my password?

Passages:

[1] Company: Acme | Document: user guide | Section: Account > Password
<chunk text>
...
```

The passage header and text are the same for every chunk type. So the plain and with-path chunk
types differ only in which chunks retrieval found, not in what the model is shown.

## 3. The process, step by step

1. **Check before the GPU is used:**
   - `MODEL_PATH` is set and is a folder;
   - the input is a retrieval file: valid JSON with `collection`, `top_k` and `questions`; every
     question has `id`, `company`, `type`, `question` and at least one retrieved chunk; ids are
     unique; every chunk has `rank`, `chunk_id`, `company`, `doc_key`, `path` and `text`;
   - every field that goes into the prompt (question, company, document, section, chunk text) is text;
   - the results folder can be made and written;
   - a partial file from an earlier job can be read, and holds only questions of this input.

   Any fault stops the job with a message that names the file, the question and the field.
2. **Skip finished work:** if `<collection>_answers.json` already exists, stop without loading the model.
3. **Resume:** read the partial file of a job that was cut off, and answer only the questions left.
4. **Load the model** with vLLM: bf16, a 32,768-token window, 90% of GPU memory (the same as enrichment).
5. **Answer in batches of 100**, greedy (temperature 0, so the same input gives the same answer),
   at most 600 new tokens per answer. After each batch, save all answers so far in
   `<collection>_answers.partial.json` (written to a temporary file, then renamed).
   If the model gives fewer replies than questions in a batch, the job stops; the earlier batches
   stay in the partial file.
6. **Finish:** write the final file in question order, remove the partial file, and print and log:
   load and generation time, prompt and new tokens, answers cut off at the 600-token cap, answers
   with the "could not find" sentence, and answers with thinking tags.

**Answer record:** `{"id", "company", "type", "question", "answer", "finish_reason",
"retrieved_chunk_ids"}`. `finish_reason` is `length` when the answer hit the cap.

## 4. The models

| Model | Size | Notes |
|---|---|---|
| Qwen3-32B | 32B | thinking off |
| Qwen3-32B-FP8 | 32B, 8-bit | thinking off |
| Qwen3-30B-A3B | 30B mixture of experts (3B active) | thinking off |
| Qwen3-8B | 8B | thinking off |
| Qwen2.5-32B-Instruct | 32B | |
| Qwen2.5-7B-Instruct | 7B | |
| Mistral-Small-3.2-24B-Instruct-2506 | 24B | Mistral's own tokenizer and format |

The settings follow from the folder name: a `qwen3` model gets `enable_thinking: False` (and a
thinking tag in an answer is reported as a warning); a `mistral` model is loaded with
`tokenizer_mode`, `config_format` and `load_format` set to `mistral`. vLLM 0.11.2.

## 5. Running it on the cluster

The job runs on Explorer with one H200 for at most 1 hour. Cluster paths: the script and job in
`~/answering/`, the input in `~/answering/input/`, results in `~/answering/results/`.

1. Upload `src/answering/run_answer.py` to `~/answering/` and one retrieval file to `~/answering/input/`.
2. Submit, naming the model folder (and the input file if it is not `plain_chunks_top5.json`):
   `sbatch --export=ALL,MODEL_PATH=<model folder>,INPUT_FILE=<file> answer.sbatch`
3. The job stops in seconds if the model folder is missing, the GPU is not an H200, or PyTorch cannot
   use it. It waits up to 90 minutes for the real input file (over 1 MB), so a job can be queued
   before the upload ends.
4. If the job hits the time limit, submit it again: it continues from the partial file.
5. Copy `<model>/<collection>_answers.json` and `run_log.jsonl` into `output/answers/<source>/<model>/`.

## 6. Numbers on our data (the committed answers)

- 84 answer sets: 7 models × 4 sources × 3 chunk types, each answering all 1,071 questions (89,964 answers).
- 133 answers (0.15%) hit the 600-token cap. They come from 11 questions that ask for long lists.
  They are kept as they are and flagged as `cut_off` for the judge.
- The run log's `no_answer` counts answers that contain the "could not find" sentence anywhere.
  Some models add it to a real answer, so to compare refusals count answers that are only that sentence.
- The file names keep the run names of the retrieval files they were made from, for example
  `plain_chunks_filtered_answers.json`. The judge's batches and labels refer to these names.

## 7. Tests

`pytest tests/answering` (180 tests) needs no GPU and no cluster.

`test_run_answer.py` (61) swaps vLLM for a fake module whose model gives fixed replies:

- the user message, the rules (the exact refusal sentence, the sources line), the answer record;
- a full job: every question answered in order, the same rules and greedy settings, the run log;
- saving after each batch, a second job answering only what is left, a partial file that already
  answers everything (finished without loading the model), and a finished file stopping the job;
- counting cut-off, "could not find" and thinking-tag answers; the Qwen3 and Mistral settings;
- **negative cases**, each stopping before the model loads with a message that names the fault:
  an unset or wrong `MODEL_PATH`; an input that is missing, not JSON, not UTF-8, not a retrieval file,
  missing a field, with a duplicate id, a question with no chunks, or a prompt field that is not text;
  a results folder that cannot be made or written; a broken partial file, or one from another input;
- **problems while running:** too few replies from the model, a full disk while saving, and a run
  log that cannot be written (the answers are saved first);
- every committed `output/retrieval/*/*_top5.json` passing the input check.

`test_answer_sbatch.py` (5) runs the job file with bash and a temporary home folder, and checks that
it stops on an unset `MODEL_PATH`, a missing model folder, an empty `run_answer.py`, and a node
without an H200, before any GPU work.

`test_answers_on_real_data.py` (114) checks the 84 committed answer sets: 7 models per source and 3
sets per model; each answers all 1,071 questions in the order of its retrieval file, with exactly the
chunk ids that file gave, a non-empty answer and a known `finish_reason`; every model folder has a
run log and no leftover partial files; and 133 answers hit the token cap.

Not tested: the real model load and generation, which need vLLM and a GPU.
