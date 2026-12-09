# Are the top 5 chunks complete? (plain chunks, all four sources)

For all 1,071 questions: do the 5 retrieved plain chunks hold what the benchmark's supporting facts say a
complete answer needs? Done on 9 December 2026.

- One folder per source: `md_plain/`, `docx_plain/`, `pymupdf_plain/`, `docling_plain/`. Each holds its batches, `key.json`, labels, `results.json` and `tally_output.txt`.
- `make_batches.py <folder>` makes `batch_N.txt` (20 questions each, 54 batches; 2 questions of the previous batch are judged again) and `key.json`.
- `judge_prompt_template.md` is the judge's instruction. The judge was Claude Sonnet (medium effort), one agent per batch, with the batch and labels paths filled in.
- `labels_N.json` holds the labels: for each question and each expected passage, `full`, `part` or `none`.
- `tally.py <folder>` checks the labels and counts. A question is **complete** when every passage is `full`, **missing** when every passage is `none`, else **partial**. Output: `tally_output.txt`.

Results (complete / partial / missing, of 1,071 questions):

| Source | Complete | Partial | Missing | Same verdict on repeats |
|---|---|---|---|---|
| Markdown | 453 (42.3%) | 259 (24.2%) | 359 (33.5%) | 103 of 106 |
| DOCX | 468 (43.7%) | 266 (24.8%) | 337 (31.5%) | 102 of 106 |
| PDF, PyMuPDF | 418 (39.0%) | 270 (25.2%) | 383 (35.8%) | 105 of 106 |
| PDF, Docling | 444 (41.5%) | 271 (25.3%) | 356 (33.2%) | 105 of 106 |

No person checked the labels.

## With-path chunks (all four sources)

The same check on the with-path chunks (`data/retrieval/company_filter/chunks_with_path_filtered_top5.json` and its docx, pymupdf and docling versions). Folders: `md_path/`, `docx_path/`, `pymupdf_path/`, `docling_path/`. Run `make_batches.py <name>_path` and `tally.py <name>_path`.

To use fewer tokens, this run differs from the plain run:

- **Script pre-check:** a passage whose word 3-grams are at least 80% found in the top 5 chunk text is labelled `full` by script (on the plain data this was right every time, 1,156 of 1,156). These labels are in `auto_labels.json`; the judge does not see them. A question whose passages are all auto-labelled skips the judge. Nothing is auto-labelled `none`, because that was unreliable.
- **No repeated questions** (the plain run judged 2 questions of the previous batch again).
- **Batches of 30** questions, 26 or 27 per source, two batches per agent.
- **Judge:** Claude Sonnet at low effort (plain run: medium). No calibration of low against medium was done.

| Source | Complete | Partial | Missing |
|---|---|---|---|
| Markdown | 799 (74.6%) | 203 (19.0%) | 69 (6.4%) |
| DOCX | 795 (74.2%) | 205 (19.1%) | 71 (6.6%) |
| PDF, PyMuPDF | 784 (73.2%) | 215 (20.1%) | 72 (6.7%) |
| PDF, Docling | 786 (73.4%) | 209 (19.5%) | 76 (7.1%) |

Some judge agents read long passages in shortened form, so a few `part` and `full` calls are less certain. No person checked the labels.
