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
