# Handoff: how retrieval quality maps to answer behaviour (Findings 4 and 5)

This file is the brief for an AI agent. Read it fully, then read `README.md`, `AGENTS.md` and `FINDINGS.md` in the repo root.
All numbers marked **MOCK** were invented to show a layout. Never copy them into results.

## 1. Goal

For each question, we know (a) whether the top 5 retrieved chunks held the full, part or none of the answer, and (b) what each of the 7 answering models said, as judged. Map the two together to see:

- When retrieval is **complete**: does the model answer correctly, or wrongly say "could not find"?
- When retrieval is **partial**: does it answer partly (faithful), refuse, or answer fully anyway (**overreach**, a warning sign)?
- When retrieval is **missing**: does it refuse (good), or invent an answer?
- Then: once retrieval is complete, which model property explains the differences (generation, size, architecture, precision, maker)?

Scope: **plain chunks and enriched chunks only**, for all 4 document types. Path chunks are excluded because no retrieval-completeness labels exist for them yet.

## 2. Findings in order (one at a time, later ones build on earlier ones)

1. **Finding 5 (this task): retrieval state versus answer behaviour.** Join the two label sets per question. Build the tables in section 6.
2. **Finding 6 (next): model effect when retrieval is complete.** Reuse the same joined table, keep only `complete` questions, compare the 7 models and the factors in section 7. Do not start it before Finding 5 is agreed.
3. **Finding 4 (separate, later): completeness labels for path chunks**, using the same method as Findings 2 and 3. Only after that can path chunks join the tables.

Add each finding to `FINDINGS.md` on its own, below the previous one. Do not edit Findings 1 to 3.

## 3. Data you need

### 3.1 Retrieval completeness (per question)

`experiments/retrieval/completeness/<source>_<chunk>/results.json`

- `<source>`: `md`, `docx`, `pymupdf`, `docling`. `<chunk>`: `plain` or `enriched`. That is 8 folders.
- `results.json["questions"]` maps question id (for example `q0008`) to `complete`, `partial` or `missing`.
- Rule (in `tally.py`): **complete** = every expected passage labelled `full`; **missing** = every passage `none`; otherwise **partial**.
- The judge was Claude Sonnet (medium effort). Labels are per question, not per chunk. No person checked them.
- All 1,071 questions are labelled in every folder. `tally_output.txt` in each folder has the counts.

| Source | Plain: complete / partial / missing | Enriched: complete / partial / missing |
|---|---|---|
| md | 453 / 259 / 359 | 792 / 219 / 60 |
| docx | 468 / 266 / 337 | 803 / 209 / 59 |
| pdf_pymupdf | 418 / 270 / 383 | 760 / 242 / 69 |
| pdf_docling | 444 / 271 / 356 | 786 / 217 / 68 |

### 3.2 Answers and their judge labels (per question, per answering model)

- Raw answers: `output/answers/<format>/<model>/<collection>_answers.json` with `<format>` in `md`, `docx`, `pdf_pymupdf`, `pdf_docling`. Answers end with `(Sources: [1], [3])`, the ranks of the chunks used. The retrieved chunks are in `retrieved_chunk_ids`.
- Collections to use (these match the retrieval files that the completeness judging read):

| Format | Plain collection | Enriched collection |
|---|---|---|
| md | `plain_chunks_filtered` | `enriched_chunks_filtered_reranked` |
| docx | `plain_chunks_docx_filtered` | `enriched_chunks_docx_filtered_reranked` |
| pdf_pymupdf | `plain_chunks_pymupdf_filtered` | `enriched_chunks_pymupdf_filtered_reranked` |
| pdf_docling | `plain_chunks_docling_filtered` | `enriched_chunks_docling_filtered_reranked` |

- Judge labels for the answers (`correct`, `partly`, `wrong`, `no_answer`) cover all 1,071 questions for all 84 answer sets (7 models × 4 formats × 3 chunk types; ignore the path sets). They are spread over `experiments/answering/judge_answers/round1` to `round6` (`labels_N.json`, `key.json`).
- **The final per-question label table is built in memory** by `experiments/answering/judge_answers/score_seven_models.py` (variable `by_set`: answer set name `format/model_folder/collection` to question id to label). It is not saved as a file.
  **Do this:** add a small separate script that reuses that loading logic and writes `by_set` to a new JSON file. Do not edit `score_seven_models.py` and do not overwrite any existing result file.
- Read `experiments/answering/judge_answers/README.md` and `step_by_step.md` for how labels were made. Key facts: a judge read each answer next to the benchmark's supporting facts; an answer that is only the exact "could not find" sentence is `no_answer` without a judge; word-for-word identical answers share a label; scores are out of 100 (correct + 0.5 × partly).

### 3.3 The 7 models

| Model folder | Generation | Size | Architecture | Precision |
|---|---|---|---|---|
| Qwen3-32B | Qwen3 | 32B | dense | bf16 |
| Qwen3-32B-FP8 | Qwen3 | 32B | dense | FP8 |
| Qwen3-30B-A3B | Qwen3 | 30B (3B active) | MoE | bf16 |
| Qwen3-8B | Qwen3 | 8B | dense | bf16 |
| Mistral-Small-3.2-24B-Instruct-2506 | 3.2 | 24B | dense | bf16 |
| Qwen2.5-32B-Instruct | Qwen2.5 | 32B | dense | bf16 |
| Qwen2.5-7B-Instruct | Qwen2.5 | 7B | dense | bf16 |

Sizes in `score_seven_models.py` are more exact (for example 32.8B). Maker (Alibaba or Mistral) is a factor in Finding 6, not a column in the tables.

## 4. Join key

Question id (`qNNNN`) is shared. For one document type and chunk type: retrieval state from `results.json` (section 3.1) joined to the answer label of each of the 7 models (section 3.2). Check the join: every question must have 7 labels and one retrieval state, or stop and report.

## 5. Behaviour labels (derived from retrieval state plus judge label)

| Retrieval state | Judge label | Behaviour name |
|---|---|---|
| complete | correct | Correct |
| complete | partly | Under-answer |
| complete | wrong | Wrong |
| complete | no_answer | Refused (a miss, because the answer was there) |
| partial | partly | Faithful (matches partial evidence) |
| partial | correct | **Overreach** (flag: answer fuller than the chunks support) |
| partial | wrong | Wrong |
| partial | no_answer | Refused |
| missing | no_answer | Refused (good) |
| missing | correct or partly | **Overreach** (flag) |
| missing | wrong | Invented wrong answer |

Reasoning: the companies are fictional, so the model cannot know missing facts from memory. A fully correct answer on partial or missing evidence is inference, a lucky guess, a lenient judge or invention. It is a flag, not a verdict.

## 6. Tables to produce (no verdict columns)

For each document type (4) and each chunk type (plain, enriched), one table: **8 tables**. Rows are the 7 models. Header shows the number of questions in each retrieval state. Columns, with explicit names:

`Model | Generation | Size | Complete: answered correctly | Complete: answered partly | Complete: answered wrong | Complete: said "could not find" | Partial: answered partly (faithful) | Partial: answered fully (overreach) | Partial: answered wrong | Partial: said "could not find" | Missing: said "could not find" | Missing: answered correctly or partly (overreach) | Missing: answered wrong`

- Percentages are shares within that retrieval state for that model; show the question count beside or in the header (the "missing" group is small for enriched, about 60 to 70 questions).
- Also give per model and state the score out of 100 with a 95% interval (bootstrap over questions, 4,000 draws, seed fixed and recorded, as in `score_seven_models.py`).
- Add one summary table per document type comparing plain versus enriched per model (same columns, differences with 95% intervals; call it a tie when the interval holds 0, as in AGENTS.md rule 9).

**MOCK layout only (Markdown, plain, one model):**
Qwen3-32B | Qwen3 | 32B | 85% | 0% | 13% | 2% | 30% | 36% | 9% | 25% | 88% | 4% | 8%

## 7. Finding 6 (later): which factor matters when retrieval is complete

Keep only `complete` questions. Per model: n, score with 95% interval, shares of correct, partly, wrong, "could not find". Then factor gaps with 95% intervals, comparing like with like where possible:

- Generation: Qwen3-32B vs Qwen2.5-32B.
- Size: Qwen3-32B vs Qwen3-8B; Qwen2.5-32B vs Qwen2.5-7B.
- Architecture: Qwen3-30B-A3B vs Qwen3-8B and vs Qwen3-32B.
- Precision: Qwen3-32B-FP8 vs Qwen3-32B.
- Maker: Mistral-Small-3.2-24B vs the Qwen models (confounded with generation, so say so).

Report gaps and intervals only. The author will decide the conclusions.

## 8. Optional check: are "overreach" answers real inference or invention?

The base tables cannot tell. Check a sample only (tokens are limited):

- **Sample:** per document type and chunk type, 50 flagged answers (a `correct` answer on `partial` retrieval), random with a fixed recorded seed, spread over the 7 models with at least 5 per model. About 400 in total. Add 5 control cases per combination from `complete` and `correct`. Skip `missing` in the first pass.
- **What the judge reads:** the question, the answer (without the Sources part), the 5 retrieved chunks, and only the expected passages labelled `part` or `none` for that question. Leave out the full supporting facts. Group the cases by question so shared chunks appear once.
- **Question to the judge:** does the answer state anything that the chunks do not contain? Label each case `supported`, `partly supported` or `unsupported`.
- **Judge settings:** Claude Sonnet at low effort, one subagent per batch of about 20 cases, told to open only its batch file and write one labels JSON. Before trusting a cheaper model, run Haiku and Sonnet on the same 30 cases and use Haiku only if they agree on about 90% or more. Spot-check about 10 cases by hand.
- **Limits:** 50 per combination gives only a rough overall rate (about ±14 points at worst). Do not report it per model.

## 9. Token estimate (rough, not measured)

- Base tables (section 6): about 60k to 100k tokens of agent work. No new judging.
- Sampled overreach check (section 8): about 1.5M tokens. A full check would be about 20M, so do not run it.
- Anchor: judging the 216 enriched completeness batches used about 16M tokens (about 76k per batch).
- Concurrent subagents are limited to 20 at a time.

## 10. Repo rules (from `AGENTS.md`)

- Run from the repo root with the project's `.venv` (Python 3.12), `python -m <module>` for modules.
- Simple, plain Python with a short comment on each step; small functions; copy the nearby style.
- `pytest` must stay green (251 tests). Add a test for new behaviour; new test folders go in `pytest.ini`.
- Do not overwrite finished results: `output/answers/`, `output/retrieval/` and the judge's `round*/labels_*.json` are the evidence behind the README tables. New output goes next to them in new files.
- Do not commit unless asked. Never commit `.venv/`, `models/`, `data/chroma_db/`, `data/qdrant_storage/`, `data/dataset/`, keys or credentials.
- Commit message, when asked: one sentence saying what was added and why.
- Quote differences with a 95% interval. The judge is an LLM and no person has checked it.

## 11. Deliverables

1. A script that exports the per-question answer labels (section 3.2) and joins them to the retrieval state (section 4), with its output file.
2. The 8 tables from section 6 plus the plain-versus-enriched summary, as files in this folder and as a short write-up.
3. Finding 5 added to `FINDINGS.md` as a new point below Finding 3, counts and intervals only.
4. A list of anything that did not match (missing labels, ids that do not join, odd label values).
5. Later, on request: Finding 6 (section 7) and the sampled check (section 8).

## 12. Things to flag, not hide

- The enriched "missing" group is small, so its percentages are noisy.
- Plain and enriched answer sets were produced from different retrieval files, so the number of questions in each retrieval state differs by chunk type. Always show counts.
- Maker is confounded with generation (all the Qwen models are from Alibaba).
- The completeness judge and the answer judge are both Claude Sonnet and unchecked by a person.
