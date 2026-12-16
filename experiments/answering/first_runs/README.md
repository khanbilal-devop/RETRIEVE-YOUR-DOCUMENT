# The first answer runs (history)

These are the first answer runs, made on 5 and 6 December 2026 while the answering layer was being
built. They are kept as they were, to show how the design changed. **No result in the repo uses
them**; the final answers are in `output/answers/`.

| Folder | Answers | Retrieval it used |
|---|---|---|
| `plain_chunk/` | `plain_chunks_answers.json` for 4 models | plain chunks, Markdown, **no company filter** |
| `chunk_with_path/` | `chunks_with_path_answers.json` for 4 models (and a copy of the plain answers) | with-path chunks, Markdown, **no company filter** |
| `enriched_chunk/` | `enriched_chunks_filtered_reranked_answers.json` for 3 models | enriched chunks, Markdown, with the company filter |

The 4 models: Qwen3-32B, Qwen2.5-32B-Instruct, Qwen2.5-7B-Instruct, Mistral-Small-3.2-24B-Instruct-2506.
Each model folder has its answers and a `run_log.jsonl`. `plain_chunk/` and `chunk_with_path/` also keep the
`run_answer.py` and `answer.sbatch` of that time, and the Slurm logs.

**Why they were replaced.** Without the company filter, a question could get chunks from another
company that used the same words. All later retrieval searches only the question's own company, and
every answer set was made again from those files (`output/answers/`).

**Duplicates.** The enriched answers here are byte-for-byte the same as
`output/answers/md/<model>/enriched_chunks_filtered_reranked_answers.json`; the plain answers in
`chunk_with_path/` are the same as those in `plain_chunk/`. Qwen3-32B has no enriched answers here.

The `run_answer.py` here is an early version of `src/answering/run_answer.py`: the same prompt,
without saving in batches or the input checks.
