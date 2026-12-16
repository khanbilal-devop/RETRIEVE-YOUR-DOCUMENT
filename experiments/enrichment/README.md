# Choosing the enrichment model

Before enriching all 11,984 chunks, four models were run on the same 50 test chunks with the same
three prompts, and scored. The model chosen, Qwen2.5-32B-Instruct, then enriched every chunk
(layer 4, `src/enrichment/`).

| Path | What it is |
|---|---|
| `sample50.json` | the 50 test chunks: seed 5130, at most 2 per document, 10 per company split by kind (table, list, normal prose, very short prose) |
| `summary_and_questions_enrichment/<model>/` | each model's summary and questions for the 50 chunks, by company, with `run_info.json` (times, tokens, bad replies) and the Slurm log |
| `keyword_enrichment/<model>/` | the same for keywords |
| `related_words_enrichment/<model>/` | the same for related words |
| `merged_enriched_chunks/merge.py` | joins the three results of a model into one enriched chunk per test chunk (the merged files are not committed; run it to make them) |
| [`evaluation/`](evaluation/README.md) | how the four models were scored: rule checks, a blind reading, the final score and a size-versus-quality chart |

The models: Qwen2.5-7B-Instruct, Qwen2.5-32B-Instruct, Qwen3-32B and Mistral-Small-3.2-24B-Instruct-2506.
The result folders were made on the Explorer cluster by the three step scripts in
`src/enrichment/steps/` (one job per model and prompt; see `src/enrichment/docs/rules_for_enrichment.md`).

**Result:** final score = 70% reading + 30% rules: Qwen2.5-32B 94.2, Mistral-24B 91.6,
Qwen3-32B 91.0, Qwen2.5-7B 81.5. The reading scores were given by Claude, not a person, so the gaps
among the top three are small.

Re-run the scores from the repo root:

```bash
python experiments/enrichment/evaluation/score_rules.py
python experiments/enrichment/evaluation/final_score.py
```
