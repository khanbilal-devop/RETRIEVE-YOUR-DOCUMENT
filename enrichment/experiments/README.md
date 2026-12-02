# Semantic enrichment: experiment notes

These are my notes for the final report. They cover how we ran the enrichment, what went wrong,
what we fixed, and what we found. Everything is kept as it was, with the prompts, scripts and logs.

## What the enrichment does

For each chunk, an LLM gets the rules, the whole document, the section path and the chunk.
It returns a summary, up to 5 questions, keywords and related words. A small check then
keeps only the keywords that really appear in the chunk text.

## Setup (same for both runs)

| Item | Value |
|---|---|
| Cluster | Northeastern Explorer (Slurm), `gpu` partition |
| GPU | NVIDIA H200, 141 GB (driver 570.86.15, CUDA 12.8) |
| Per job | 1 GPU, 4 CPUs, 32 GB RAM |
| Model | Qwen2.5-7B-Instruct, stored and loaded in bfloat16 (15 GB, not quantized) |
| Python | 3.12.16 in `~/enrich-env` |
| Libraries | transformers 5.24.0, PyTorch built for CUDA 12.8 (`+cu128`) |
| Generation | plain Transformers `generate()`, `do_sample=False` (same input gives the same reply), `max_new_tokens=800` |
| Input | 234 Markdown documents, 2,916 chunks, 5 companies |

The model is loaded once per job. Each chunk is its own fresh prompt, so nothing carries over between chunks.

## Run 1: first prompt, partial

Folder: `run1_first_prompt_partial/` (prompt in `prompt.txt`, log in `logs/`)

- Job 12265518 on node d4054. It was cut off by the 1-hour time limit.
- Done: 67 files, 904 chunks (Aventro 46 of 50 files, Cendara 21 of 40). The 3 other companies never started.
- About 4 seconds per chunk on these early documents.
- 4 Aventro files were skipped because the document name did not match (see "Problems" below).
- Results: 0 bad JSON, 310 of 7,501 keywords dropped (4.1%), 3.3 questions per chunk.

## Run 2: full corpus with stricter keyword rules

Folder: `run2_full_corpus_h200/` (prompt, script, job file, results, one log per job)

A chain of six 1-hour jobs, each waiting for the one before it (`--dependency=afterany`).
The script skips files that already have output, so each job carried on where the last stopped.

| Job | Chunks done | Time in the loop | How it ended |
|---|---|---|---|
| 12271128 | 940 | 3,453 s | time limit (as planned) |
| 12271129 | 688 | 3,366 s | time limit |
| 12271130 | 536 | 3,297 s | time limit |
| 12271131 | 535 | 3,569 s | time limit |
| 12271132 | 217 | 1,340 s | finished the last 19 files |
| 12271133 | 0 | none | "all done, nothing to do", left at once |

- Total: 2,916 chunks in about 15,000 s (4.2 hours of GPU time), an average of **5.15 s per chunk**.
- Speed got slower along the way: 3.7 s per chunk in job 1 and 6 to 7 s in jobs 3 and 4. Later documents
  (handbooks, catalogs, specs) are longer, and the whole document is sent with every chunk.
- Time between jobs: some waited in the queue for more than an hour after the one before it ended.
- All 234 files and all 2,916 chunks were enriched. No document was missing.

### Results by company

| Company | Files | Chunks | Bad JSON | Keywords kept | Dropped | Drop rate | Chunks with no questions |
|---|---|---|---|---|---|---|---|
| Aventro Motors | 50 | 536 | 0 | 3,367 | 97 | 2.8% | 11 |
| Cendara University | 40 | 849 | 1 | 6,288 | 154 | 2.4% | 7 |
| CloudWay-24 | 37 | 381 | 0 | 2,452 | 69 | 2.7% | 6 |
| Velvera Technologies | 38 | 462 | 3 | 3,966 | 27 | 0.7% | 20 |
| ZX Bank | 69 | 688 | 0 | 5,673 | 82 | 1.4% | 7 |
| **Total** | **234** | **2,916** | **4** | **21,746** | **429** | **1.9%** | **51** |

Run 1 against run 2: the keyword drop rate went from 4.1% to 1.9% with the stricter rules.
Average questions per chunk stayed about 3.2 to 3.3.

## Problems we hit and how we fixed them

1. **Download killed on the login node.** Heavy work on `explorer-02` gets killed. Fix: do it on a compute node with `srun`.
2. **"NVIDIA driver too old".** The first PyTorch we installed (`2.15.0+cu132`) was built for CUDA 13.2, but the node's driver supports up to CUDA 12.8.
   We cannot change the driver. Fix: reinstall PyTorch built for CUDA 12.8 (`--index-url .../whl/cu128`).
3. **The model reloaded every time.** Each `python script.py` is a new process, and GPU memory is freed when it ends.
   Fix: load the model once and loop over all the chunks inside one script.
4. **Document name mismatch.** The documents have extra spaces, a leading space, and long dashes (–) where the chunk file names have normal ones (-).
   Run 1 skipped 4 Aventro files because of it. A local check showed 9 files would have been missed. Fix: compare names after lowercasing,
   collapsing spaces and making all dashes the same. After that, all 234 files matched.
5. **Lost log lines.** Python holds its printing until the end, so a job killed at the time limit lost its "no document found" lines.
   Fix: `flush=True` on the prints, and a "saved" line after each file.
6. **Time limit.** One hour was not enough for the whole corpus (about 4 hours were needed). Fix: a chain of six 1-hour jobs plus a resume step in the script
   (skip files that already have output, and check what is left before loading the model so extra jobs end at once).
   Files are written under a temporary name and then renamed, so a job killed mid-write cannot leave a half-written file.
7. **Job limit.** The cluster stops one user from having more than about 8 submitted jobs. A second chain (A100) was refused and cancelled.
   The A100 speed comparison was not done.
8. **Keyword hallucination.** In run 1, 4.1% of keywords were not in the chunk. The wrong ones were word-form changes
   (`prerequisites` for `prerequisite`), reordered or joined words, changed capital letters or quote marks,
   and words taken from other parts of the whole document. Fix in run 2: much stricter keyword rules in the prompt.

## Findings from run 2

- **4 chunks with bad JSON** (3 Velvera, 1 Cendara): `phone_catalog` chunk 14, `velvera_core` chunk 5, `build_your_own` chunk 2,
  `student_handbook` chunk 1. They are big spec tables or a table of contents. The model ignored "up to 8 keywords", listed dozens, and hit the
  800-token cap in the middle of a list, so the JSON was cut off. The raw reply is saved in each. Fix prepared (not yet run): "at most 8" with
  "never more than 8", a rule for lists and tables, `max_new_tokens=2048`, and trimming in code (8 keywords, 8 related words, 5 questions).
- **51 chunks with no questions**: all are tiny contact, address, reference or closing lines (4 to 26 words). This is correct behaviour.
- **744 chunks with exactly 5 questions** (the maximum). Not yet checked for padding.
- **3 chunks with no keywords.**

### Quality check of Aventro Motors (536 chunks, 9 chunks read in full)

- **Summaries: good.** Accurate, nothing invented. Small flaw: 35 start with "The chunk..." or "This text...", and a few just repeat the chunk.
- **Questions: mostly good, three flaws.** 14 are vague ("What does this section provide?" appears 5 times). 20 questions appear in more than one chunk
  (for example "Where is Aventro Motors Pvt. Ltd. located?" 4 times, from repeated address lines).
- **Keywords: valid but uneven.** Everything kept is in the chunk. But on lists it copies whole instructions ("Keep an emergency kit"),
  and on tables it uses column names and values (`Petrol`, `Base`, `X`, `ZX`, `Lakh`). Some dropped keywords were right but only appear in the path
  (`Aero`), so the check could also accept path words.
- **Related words: the weakest part.** Mostly they repeat words from the chunk instead of giving other ways to say it
  (for the boot chunk, `trunk` or `tailgate` would be useful, but it never gave them). The most common ones across chunks are
  topic words: `service center` (55), `contact` (45), `safety` (42), `infotainment` (41).

## Decisions and next steps

- **Split the prompt into three** (decided, not built yet):
  1. summary and questions, with the whole document and the chunk;
  2. keywords, with the chunk and its path only (no document, so no words leak in from other places);
  3. related words, with the chunk and its path only.
  Each prompt has fewer rules, replies are short (so no cut-off JSON), and one task can be redone without the others.
- **vLLM next**, for speed (vLLM is for speed only, not quality; the version is chosen below).
  It helps because: (a) it runs many prompts at once, and a single prompt
  leaves the GPU mostly waiting on memory reads; (b) prefix caching reuses the saved notes (KV cache) of the shared rules and document.
  For this, the prompt order must be: rules, whole document, then the path and chunk, because only an identical start can be reused.
- **Improve the process by comparing models** (decided): same sample of chunks, same prompts, several models, scored with our own quality test.
  See "Choosing the models" below.
- **Speed comparison dropped** (Dec 2026): we will not run the same prompt in plain Transformers against vLLM. vLLM is the engine for the
  model comparison. The plain-Transformers numbers from runs 1 and 2 (5.15 s per chunk on average, for a different and longer prompt) stay
  in these notes as a record only. The plain-Transformers environment (`~/enrich-env`) is kept only as a fallback, in case a model does not
  run in vLLM.
- Review the other four companies the same way as Aventro.
- Possible improvement: let the keyword check also accept words from the section path.
- A100 comparison was planned but not done (see problem 7). Baseline to beat: H200, plain Transformers, 5.15 s per chunk on average.

## Choosing the models for the comparison

Order of work: (1) pilot vLLM on the cluster, (2) choose the models, (3) choose the test sample of chunks,
(4) fix the prompts (the three-prompt split above), (5) run every model on the same sample and score the results with
our own quality test. Step 2 is done and written here. The quality test (step 5) is not built yet.

### Criteria

A model must pass all six gates to be a candidate:

| # | Gate |
|---|---|
| 1 | Open weights, an instruct or chat version, and a license that allows research use |
| 2 | Full-precision (bfloat16) weights of 70 GB or less, so up to about 32B parameters. This leaves over 60 GB of the H200's 141 GB for the saved notes (KV cache) |
| 3 | Context window at least 1.5 times our longest prompt. Estimate for the worst case: the longest document (CloudWay-24 "Mumbai Inbound & Outbound Flights", 21,820 characters, mostly a table of codes) is about 7,000 tokens, plus the biggest chunk, the rules and a 2,048-token reply, so about 11,000 tokens. The window should be at least 16,000. The token count is an estimate and still has to be measured with the tokenizer on the cluster |
| 4 | Supported by the vLLM version we can run, and it really loads in the vLLM pilot (so far only "listed as supported") |
| 5 | Downloadable on the cluster now, with no access request pending |
| 6 | Thinking can be switched off (or the model has no thinking mode). Thinking mode adds a long reasoning passage before the answer, which multiplies the time and mixes into the reply. Reasoning ability is still wanted, and thinking on or off can be a separate small test |

Then, to choose between candidates: (7) the published instruction-following score (IFEval), used only to shortlist, because the
scores come from different set-ups and modes; (8) our own quality test on the sample, which makes the decision.

Fair test rules: same sample, same prompts, bfloat16 for every model, `do_sample=False`, same output limit.
For the report we record, for each model: parameters (billions), seconds per chunk, and the quality score,
and plot size against quality and speed against quality.

### The four models (decided)

Each step from one model to the next changes one thing: size (1 to 2), generation (2 to 3), maker (3 to 4).

| | Model | Parameters | bfloat16 size | Context window | License | IFEval (published) | Thinking |
|---|---|---|---|---|---|---|---|
| 1 | Qwen2.5-7B-Instruct (baseline) | 7.6B | 15 GB | 32,768 | Apache 2.0 | 71.2 | none |
| 2 | Qwen2.5-32B-Instruct | 32.8B | 65 GB | 32,768 | Apache 2.0 | 79.5 | none |
| 3 | Qwen3-32B | 32.8B | 65 GB | 40,960 | Apache 2.0 | 83.2 (thinking off), 85.0 (on) | off with `enable_thinking=False` |
| 4 | Mistral-Small-3.2-24B-Instruct-2506 | 24.0B | 48 GB | 131,072 | Apache 2.0 | not published (internal instruction-following score 84.78%) | none |

All four are dense models (no mixture-of-experts), so "size" means the same thing for each. None needs an access request on Hugging Face.
Sources: Qwen2.5 Technical Report (IFEval), Qwen3 Technical Report Table 22 (IFEval), the model cards and `config.json` files (windows, sizes).

### vLLM version: 0.11.2

The cluster's GPU driver (570.86.15) supports up to CUDA 12.8, and we cannot change it. vLLM's install docs say the standard package
was built for CUDA 12.8 up to 0.11.2, and for CUDA 12.9 from 0.12.0 on (later releases need CUDA 13). I also checked vLLM's wheel
index for versions 0.17.1 to 0.32.0, and none has a CUDA 12.8 build. So we use **vLLM 0.11.2**, in its own environment (`~/vllm-env`)
so it does not change the PyTorch in `~/enrich-env`, which holds the plain-Transformers baseline.

### Considered and left out

| Model | Why |
|---|---|
| Qwen3.5-27B (Feb 2026, IFEval 95.0, mode not stated) | needs vLLM 0.17.0 or newer, which has no CUDA 12.8 build |
| Gemma 4 31B (Apr 2026, Apache 2.0) | too new for vLLM 0.11.2 (released later than that vLLM) |
| Gemma 3 27B | gated on Hugging Face (manual access request), fails gate 5 |
| Qwen2.5-14B-Instruct (IFEval 81.0) | a good extra point for the size line if there is time |
| Qwen3-30B-A3B-Instruct-2507, Qwen3.5-35B-A3B, Gemma 4 26B A4B | mixture-of-experts: fast, but "size" means something different, so they muddy the size plot. Good for a later speed test |
| Qwen3.8-27B, Inkling 2 Mini | named on one roundup website only, not confirmed on any official page |

Possible side test: vLLM 0.32.0 (built for CUDA 12.9) on our 12.8 driver, to bring back Qwen3.5 and Gemma 4. Often a newer 12.x build runs on an older 12.x driver, but it is not guaranteed.
