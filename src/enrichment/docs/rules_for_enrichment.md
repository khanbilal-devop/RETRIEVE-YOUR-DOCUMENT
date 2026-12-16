# Rules for enrichment

How we add search help to each **chunk**. If a rule changes, change it here first, then the code.

- **Input:** the chunks in `output/chunks/` and the original documents in `input/datasets/`.
- **Output:** the same chunks, each with an `enrichment` block, in `output/enriched_chunks/`.
- **Model:** Qwen2.5-32B-Instruct (section 3).
- **Where it ran:** Northeastern's Explorer cluster, one H200 GPU, with vLLM (section 5).
- **Scope:** all four sources: md (2,916 chunks), docx (2,898), pdf/pymupdf (3,174) and
  pdf/docling (2,996). 11,984 chunks in all, every one enriched.

---

## 1. The idea

People ask questions in their own words, and a chunk is written in the document's words. A chunk
about "boot space" may never match someone who types "trunk size". Enrichment gives every chunk
four extra fields that sit close to how people search. The chunk's own text is never changed.

| Field | What it is | Limit | Why it helps search |
|---|---|---|---|
| **summary** | One or two plain sentences saying what the chunk is about | 40 words | matches a question about the chunk's topic, even if the wording differs |
| **questions** | Questions a person could type, fully answered by the chunk | up to 5 | a question looks most like another question |
| **keywords** | Words copied from the chunk (or its path) that a person might search | up to 8 | exact names, numbers and terms for the keyword (BM25) search |
| **related words** | Other ways to say what the chunk says, **not** written in it | up to 8 | synonyms and other names ("boot" → "trunk") that the chunk never uses |

How the fields are used later (layers 5 to 7): the summary and questions get their own vector,
the chunk text gets another, and keywords plus related words feed the BM25 keyword index. The
three searches are merged and reranked.

## 2. The strategy

1. **Stay true to the chunk.** The model may read the whole document to understand a chunk, but it
   describes only what the chunk says. No new names, numbers or facts.
2. **Keywords are checked.** Each keyword must appear in the chunk text or path as a whole word
   (capitals ignored). If not, it is dropped.
3. **Related words are checked the other way.** A related word that is already in the chunk or
   path adds nothing, so it is dropped.
4. **Fewer is fine.** The limits are maximums. A slogan or a thank-you line may get empty lists.
5. **Nothing is lost silently.** Dropped words are kept in `dropped_keywords` and
   `dropped_related_words`. A part the model could not give is named in `missing`.
6. **Each format from its own parsing.** For md the summary prompt shows the original Markdown
   file. For docx and the PDFs it shows the document as that source's parser read it (its chunks
   put back together in order). So the formats can be compared fairly.

## 3. The model

We tried four open models on the same 50 test chunks (`experiments/enrichment/sample50.json`),
with the same prompts. Each got a **rules score** (checks done by code, `score_rules.py`) and a
**reading score** (each output read and marked 0–2 on fixed questions, models hidden behind
letters A–D). The final score is 70% reading + 30% rules (`final_score.py`).

| Model | Reading | Rules | Final |
|---|---|---|---|
| **Qwen2.5-32B-Instruct** | **92.3** | **98.6** | **94.2** |
| Mistral-Small-3.2-24B-Instruct-2506 | 88.8 | 98.3 | 91.6 |
| Qwen3-32B (thinking off) | 88.0 | 97.9 | 91.0 |
| Qwen2.5-7B-Instruct | 76.0 | 94.5 | 81.5 |

Qwen2.5-32B-Instruct scored highest, so it enriched the full corpus. The scoring is in
`experiments/enrichment/evaluation/`.

## 4. The prompts

Three prompts per chunk. Each has a fixed **system** message (the rules, the same for every chunk)
and a **user** message (the chunk). They live in the three step scripts in
`src/enrichment/steps/`, and `src/enrichment/run_full.py` imports them, so the full run used
exactly the prompts we scored in the 4-model test. The model must reply with a JSON object only.

### 4.1 Summary and questions (`steps/summary_questions.py`)

This one sees the **whole document** plus the chunk.

```text
You help a search system. You get a whole document, and then one chunk (a piece) of it.
Use the document only to understand the chunk. Describe only what the chunk itself says.

Reply with only a JSON object that has two keys: "summary" and "questions".

"summary": one or two plain sentences, at most 40 words, that say what the chunk is about.
  - Give the actual facts or topic. Do not start with "The chunk", "This text",
    "This section" or anything like it.
  - Name the subject (the product, company, service or topic), so the summary
    makes sense on its own. You can take the name from the document or the section path.
  - Do not just repeat the chunk. Say it shorter.

"questions": up to 5 questions that a person could type into a search box and that
this chunk answers.
  - Each question must be fully answered by the chunk text. Never ask about anything
    the chunk does not say.
  - Each question must make sense on its own. Name the subject in the question.
    Never write "this section", "the chunk", "the document", "the text" or "the above".
  - Write them the way people really ask, in plain words, from different angles
    (what, how, how much, where, when, who). Do not ask the same thing twice in different words.
  - Five is the most, not a target. Give only as many as the chunk supports.
    If it supports just one question, give just one.
  - If the chunk has no real information (for example only a slogan or a thank-you line),
    give an empty list: [].
```

User message (the document comes first, so vLLM can reuse it for every chunk of that document):

```text
Whole document:
{document}

----------

Section path: {path}

The chunk to describe:
{text}
```

### 4.2 Keywords (`steps/keywords.py`)

This one sees **only the path and the chunk**. In early tests the whole document was where
made-up keywords came from.

```text
You help a search system. You get one chunk (a piece) of a document, and the section path it sits in.

Reply with only a JSON object that has one key: "keywords".

"keywords": up to 8 words or short phrases (1 to 4 words) that a person might search for to find this chunk.
  - Copy each keyword exactly from the chunk text or from the section path: the same spelling,
    the same word form (do not change plural or tense) and the same word order.
  - Never add a word of your own. Never join words from different places.
  - Before you list a keyword, find it in the text. If you cannot find it exactly, leave it out.
  - Prefer names, numbers, product and model names, technical terms and key nouns.
    Do not use whole sentences or instructions. For example, if the chunk says
    "Keep an emergency kit in the car", use "emergency kit", not "Keep an emergency kit".
  - If the chunk is a list or a table, do not copy its rows or column names.
    Pick the terms that best tell this chunk apart from the others.
  - Fewer is fine. If the chunk has no useful keywords (for example only a slogan or a
    thank-you line), give an empty list: [].
```

### 4.3 Related words (`steps/related_words.py`)

This one also sees **only the path and the chunk**. With the whole document it gave broad topic
words that fit many chunks.

```text
You help a search system. You get one chunk (a piece) of a document, and the section path it sits in.
People often search with different words than the document uses. Your job is to list
other words they might type to find this chunk.

Reply with only a JSON object that has one key: "related_words".

"related_words": up to 8 words or short phrases (1 to 3 words) that mean the same as something
the chunk says, but are NOT written in the chunk or in the section path.
  - Give other ways to say the same thing: synonyms, common alternative names, spelled-out forms
    of abbreviations (and the other way round), British and American spellings, informal terms.
    For example: "boot" -> "trunk"; "EV" -> "electric vehicle"; "fees" -> "charges", "costs".
  - Each related word must mean the same as something this chunk really says.
  - Do not give broad topic words that would fit many other chunks too. For example
    "information", "contact", "service", "safety" or "features". These are only a few
    examples to give you the idea, not a complete list. Use your own judgement for others.
  - Do not add names, numbers or facts that are not in the chunk.
  - Do not repeat any word that is in the chunk or in the section path.
  - Eight is the most, not a target. Do not force it. Give only the words that are really
    good: one or two is fine, and none at all is fine too. If there are no good alternative
    words (for example the chunk is only an address, a list of numbers or a slogan),
    give an empty list: [].
```

User message for keywords and related words:

```text
Section path: {path}

The chunk:
{text}
```

## 5. Where it ran: Northeastern's Explorer cluster

A 32B model needs a large GPU, so enrichment ran as a Slurm job on Northeastern University's
Explorer HPC cluster. It cannot run on a laptop.

- **Job file:** `src/enrichment/cluster/slurm/run_full.sbatch`: partition `gpu`, one NVIDIA H200 (141 GB),
  4 CPUs, 64 GB memory, 1 hour limit.
- **Software:** vLLM 0.11.2 in its own Python environment on the cluster (`~/vllm-env`).
- **Model weights:** downloaded once to the cluster's `/scratch` space; the path is in
  `src/enrichment/cluster/slurm/model.txt`. The job runs offline (`HF_HUB_OFFLINE=1`), and the vLLM and
  Triton caches also go to `/scratch`.
- **Files on the cluster:** chunks in `~/data/chunks`, documents in `~/data/document`, the
  three step scripts in `~/expirements/enrichment`, results in `~/enrichment/results`. The
  results were then copied into `output/enriched_chunks/`. Each can be changed with an
  environment variable (`CHUNKS_DIR`, `DOCS_DIR`, `SCRIPTS_DIR`, `OUT_DIR`, `SOURCES`).
- **Other jobs:** `run_summary_questions.sbatch`, `run_keywords.sbatch` and `run_related_words.sbatch`
  (same folder) ran each step alone on the 50 test chunks, once per model, for the 4-model test.
  Their results and logs stay in `experiments/enrichment/`.
- **Logs:** `src/enrichment/cluster/logs/`. The md run (Slurm job 12367984) loaded the model in 411 s and
  generated 2,916 chunks of 234 files in 272 s, about 12 minutes in all.

## 6. How it is built

- **Settings:** vLLM, bf16, 32,768-token window (prompts kept under 30,000), 90% of GPU memory,
  prefix caching, temperature 0 (the same prompt gives the same reply), at most 1,024 new tokens
  per reply.
- **Safe to rerun:** documents are handled in groups of 25, each saved on its own (written to a
  temporary file, then renamed). Documents that already have a result are skipped, and if nothing
  is left the job stops before loading the model.
- **Bad input stops early:** every chunk file is read and checked (valid JSON, a list of chunks,
  each with text `id`, `text` and `path`) before the model is loaded. A broken file stops the job
  with a message that names the file, the chunk and the fault. An empty `MODEL_PATH` stops it too,
  and so does a results folder that cannot be written. The three step scripts stop before loading
  the model if the sample file is missing or none of its chunks are found.
- **Record:** `{...chunk fields, "enrichment": {summary, questions, keywords, related_words,
  dropped_keywords, dropped_related_words}, "missing": []}`. `null` means nothing usable;
  `[]` means the model gave none.
- **Repair:** a reply that is not valid JSON is kept, with its reason, not thrown away.
  - `REPAIR=1` runs the same script in repair mode: it asks again only for the failed chunks,
    first at temperature 0 with room for 4,096 tokens, then up to 8 tries at temperature 0.5.
  - `src/enrichment/fix_unreadable_replies.py` fixes the few left, using only the model's own
    words (puts back missing quote marks and a comma, or takes the last complete JSON object).
  - A fixed chunk carries a `repaired` note with the reason. Repaired chunks: md 7, docx 16,
    pdf/pymupdf 15, pdf/docling 27. Every chunk now has an empty `missing` list.
- **One model per folder:** `output/enriched_chunks/MODEL.txt` names the model, so results from
  two models are never mixed. `run_log.jsonl` keeps the numbers of each run.

**Tests** (`tests/enrichment/`, no GPU needed: vLLM is swapped for a fake model with fixed replies):

```
tests/enrichment/
  test_steps.py                  the three step scripts: user message, reply reader, keyword and related-word checks
  test_step_runs.py              main() of each step script, end to end with a fake vLLM; early stops before the model loads
  test_run_full.py               run_full.py: finding chunk files, document text, helpers, full enrich and repair runs
  test_fix_unreadable_replies.py fixing the last unreadable replies with the model's own words
  test_enrichment_errors.py      negative tests: bad settings, broken chunk files, odd replies, folders that cannot be written
  test_enriched_on_real_data.py  every committed enriched chunk against each rule, per source (skips if the data is not there)
```

Not tested: `load_model()`, which needs vLLM and a GPU.

## 7. Open points

- The reading scores come from Claude, not a person. The 10-point gap to the 7B model is clear;
  the 3-point gaps among the top three are not.
- A prompt or rule change means a new full run.
- The 40-word limit on the summary is asked for in the prompt but not checked in code. 33 of
  11,984 summaries are longer (the longest has 65 words). A test marks this as a known failure.
