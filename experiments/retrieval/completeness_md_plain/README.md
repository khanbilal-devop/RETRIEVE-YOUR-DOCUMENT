# Are the top 5 chunks complete? (Markdown, plain chunks)

For all 1,071 questions: do the 5 retrieved plain chunks hold what the benchmark's supporting facts say a
complete answer needs? Done on 9 December 2026.

- `make_batches.py` makes `batch_N.txt` (20 questions each, 54 batches; 2 questions of the previous batch are judged again) and `key.json`.
- `judge_prompt_template.md` is the judge's instruction. The judge was Claude Sonnet (medium effort), one agent per batch, with the batch and labels paths filled in.
- `labels_N.json` holds the labels: for each question and each expected passage, `full`, `part` or `none`.
- `tally.py` checks the labels and counts. A question is **complete** when every passage is `full`, **missing** when every passage is `none`, else **partial**. Output: `tally_output.txt`.

Result: complete 453 (42.3%), partial 259 (24.2%), missing 359 (33.5%). The same question judged twice gets the same verdict 103 of 106 times. No person checked the labels.
