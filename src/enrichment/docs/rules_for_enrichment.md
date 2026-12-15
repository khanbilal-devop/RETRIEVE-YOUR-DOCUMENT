# Rules for enrichment

How we add search help to each **chunk**. If a rule changes, change it here first, then the code.

- **Input:** the chunks in `output/chunks/` and the original documents in `input/datasets/`.
- **Output:** the same chunks, each with an `enrichment` block, in `output/enriched_chunks/`.
- **Model:** Qwen2.5-32B-Instruct, picked after we scored four models (final score 94.2, against
  91.6, 91.0 and 81.5). The scoring is in `experiments/enrichment/evaluation/`.

---

## 1. The idea

People ask questions in their own words, and a chunk is written in the document's words. A chunk
about "boot space" may never match someone who types "trunk size". Enrichment gives every chunk
four extra fields that sit close to how people search. The chunk's own text is never changed.

| Field | What it is | Limit |
|---|---|---|
| **summary** | One or two plain sentences saying what the chunk is about | 40 words |
| **questions** | Questions a person could type, fully answered by the chunk | up to 5 |
| **keywords** | Words copied from the chunk (or its path) that a person might search | up to 8 |
| **related words** | Other ways to say what the chunk says, **not** written in it | up to 8 |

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

## 3. How it is built

- **Three prompts per chunk** (summary and questions; keywords; related words). Their text and
  checks live in `experiments/enrichment/` and are loaded by `src/enrichment/run_full.py`.
- **Summary and questions** see the whole document plus the chunk. **Keywords and related words**
  see only the path and the chunk.
- **Run:** vLLM, bf16, 32,768-token window, prefix caching, temperature 0 (the same prompt gives
  the same reply). A Slurm job on one H200 (`enrichment/slurm/run_full.sbatch`) did all 2,916
  chunks of 234 files in about 12 minutes.
- **Safe to rerun:** documents are handled in groups of 25, each saved on its own, and files that
  already exist are skipped.
- **Record:** `{...chunk fields, "enrichment": {summary, questions, keywords, related_words,
  dropped_keywords, dropped_related_words}, "missing": []}`. `null` means nothing usable;
  `[]` means the model gave none.
- **Repair:** 7 summary replies were not valid JSON. Six were fixed by sampled retries and one by
  putting back the quote marks and comma in the model's own reply. These carry a `repaired` note
  with the reason. Every chunk now has an empty `missing` list.

## 4. Open points

- The reading scores come from Claude, not a person. The 10-point gap to the 7B model is clear;
  the 3-point gaps among the top three are not.
- A prompt or rule change means a new full run. One output folder holds one model only
  (`MODEL.txt` guards this).
