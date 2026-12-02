# How we score the enrichment of each model

We compare four models (Qwen2.5-7B, Qwen2.5-32B, Qwen3-32B, Mistral-Small-3.2-24B) on the same
50 test chunks (`../sample50.json`), with the same prompts. Each model gets a score from two layers:

1. **Rules**: checks a computer can do. Does the output follow the rules of the prompt?
2. **Reading**: a person reads the outputs. Does the enrichment make sense?

A retrieval test (does the enrichment help search find the right chunk?) is left for the very last
stage of the project. Here the question is only: does the enrichment make sense, and does it follow the rules.

The rules below were frozen on 2 December 2026, before the keyword and related-word results came in,
so they could not be shaped to the results. If a rule ever changes, add a note here saying what and why.

## Layer 1: the rules

The script `score_rules.py` applies them. Each rule gives a pass rate from 0 to 100%, either over
chunks or over single items (one question, one keyword). A field's score is the plain average of its rules. The rule score of a model is the
average of its four field scores. A reply that could not be read as JSON is punished once, in the
"valid reply" rule, and is left out of the other rules.

### Summary

| # | Rule | Passes when | Unit |
|---|---|---|---|
| S1 | Valid reply | the reply was read as JSON with a `summary` | chunk |
| S2 | Length | 1 to 40 words | chunk |
| S3 | No filler opener | it does not start with "The chunk", "This chunk", "The text", "This text", "The section", "This section", "The document", "This document", "The passage" or "This passage" | chunk |
| S4 | Shorter than the chunk | fewer words than the chunk (checked only for chunks of 20 or more words) | chunk |
| S5 | No invented numbers | every number in the summary is also in the chunk text or its path | chunk |

### Questions

| # | Rule | Passes when | Unit |
|---|---|---|---|
| Q1 | Valid reply | the same reply as S1 | chunk |
| Q2 | Is a question | it ends with `?` | question |
| Q3 | Stands alone | it contains none of "this section", "the chunk", "this chunk", "the document", "this document", "the text", "this text", "the above", "the passage", "this passage" | question |
| Q4 | No repeats | no two questions of the same chunk share 80% or more of their words (overlap of the word sets). Checked only for chunks with 2 or more questions | chunk |
| Q5 | Stays on the chunk | at least 50% of the question's content words are found in the chunk text or its path | question |

A content word has 4 or more letters, is not a number, and is not in a short list of question
words and fillers ("what", "does", "which", "their" and so on). The list is written in the script.

### Keywords

| # | Rule | Passes when | Unit |
|---|---|---|---|
| K1 | Valid reply | the reply was read as JSON with `keywords` | chunk |
| K2 | Honest | the keyword the model gave was found in the chunk text or path (kept, not dropped) | keyword the model gave |
| K3 | Short | 1 to 4 words | kept keyword |
| K4 | Coverage | at least 1 kept keyword (checked only for chunks of 20 or more words) | chunk |

### Related words

| # | Rule | Passes when | Unit |
|---|---|---|---|
| R1 | Valid reply | the reply was read as JSON with `related_words` | chunk |
| R2 | New | the word the model gave was not already in the chunk text or path (kept, not dropped) | word the model gave |
| R3 | Short | 1 to 3 words | kept word |
| R4 | Not broad | it appears in the lists of fewer than 5 of the model's 50 chunks (a word repeated across many chunks is a topic word) | kept word |
| R5 | No invented numbers | any number in it is also in the chunk text or path | kept word |
| R6 | Coverage | at least 1 kept word (checked only for chunks of 20 or more words) | chunk |

### A gate, not a score

If any reply contains `<think>`, that run is marked invalid: thinking was not off. This only matters for Qwen3.

### What the rules do not judge

The caps (5 questions, 8 keywords, 8 related words) are enforced in the code, so they are not scored.
Whether a question can really be answered, or whether a summary is right, is for the reading layer.

### First check on real outputs

On the 200 summary-and-question replies (four models together, no single model looked at):
S2 to S5, Q2, Q3 and Q4 pass 94% to 100%, so they work as a floor and will not separate the models much.
Q5 at a threshold of 0.5 passes 94% of questions (at 0.6: 85%, at 0.8: 53%). We chose 0.5, the plain
"at least half", not a number tuned to anyone's results.

## Layer 2: the reading

Every output gets a 0, 1 or 2 on a few questions (2 = fully, 1 = partly, 0 = no).
A reason is written down for every score below 2.

### Summary

| # | Question | 2 | 1 | 0 |
|---|---|---|---|---|
| Sa | Is it accurate? | everything it says is in the chunk or its path | a small slip that does not change the meaning | a wrong or made-up fact |
| Sb | Does it get the main point? | yes | part of it; something important is missing | misses the point, or so general it could fit many chunks |
| Sc | Is it clear on its own? | it names the subject | the subject is vague (for example "the car" when the chunk is about one model) | no subject |

### Questions

| # | Question | 2 | 1 | 0 |
|---|---|---|---|---|
| Qa | Can the chunk answer them? | every question is fully answered by the chunk | one question is only partly answered, or not at all | two or more are not answered (or the only one is not) |
| Qb | Are they real and specific? | all sound like what a person would type, and name their subject | some are vague, awkward or too broad | most are |
| Qc | Do they cover the chunk? | the main facts are covered, with no overlap | some overlap, or a main fact has no question | they mostly repeat, or miss most of the chunk |

### Keywords

| # | Question | 2 | 1 | 0 |
|---|---|---|---|---|
| Ka | Are they useful search terms? | all or nearly all are names, models, numbers or technical terms a person might search for | a mix of useful and weak ones (generic words, column names, instructions) | mostly weak |
| Kb | Are they about this chunk? | they tell this chunk apart from the rest of its document | some are about the document in general | they could fit almost any chunk of the document |

### Related words

| # | Question | 2 | 1 | 0 |
|---|---|---|---|---|
| Ra | Do they mean the same as something in the chunk? | every one does | one or two are off | most are off or wrong |
| Rb | Would a person really type them? | common synonyms, other names, spelled-out terms | some are odd, rare or too broad | mostly odd or broad |

### Special cases

- **Empty list of questions or keywords:** 2 on every question if the chunk has no real information
  (an address, a slogan, a thank-you line). 0 on every question if the chunk does have real information.
- **Empty list of related words:** 2 on both if the chunk has no obvious other words, 1 on both if some
  obvious ones were missed (the prompt allows an empty list, so it is never a 0).
- **Bad reply** (no usable output): 0 on every question of that field.

### Scoring

A field's score for one chunk is the average of its questions, as a share of 2 (so 0 to 100).
The reading score of a model is the average of its four field scores over the 50 chunks.

### How the reading is done

1. `make_reading_pack.py` writes `reading_pack.md`: every chunk with the four models' outputs side by side,
   labelled A, B, C and D. The letters are shuffled for each chunk with a fixed seed, so nobody can tell
   which model is which. The key is in `reading_key.json`.
2. The reader goes chunk by chunk and scores all four outputs of a chunk together, so the same standard
   is used for all four models.
3. The scores and reasons go into `reading_scores.json`, by letter. Its format is at the top of `final_score.py`.
4. `score_rules.py` works out the rule scores. Run it only after the reading is finished:
   its output names the models, so running it earlier would spoil the blind reading.
5. `final_score.py` opens the key, works out the reading score of each model, joins it with the rule
   score at 70/30, and writes `final_scores.json`. It refuses to open the key until all 50 chunks are
   scored, so the reading stays blind. A model whose run had thinking on is marked invalid.

The reader is Claude, an AI model. To check that its scores can be trusted, a person can score 10 chunks
too, and we compare. If we disagree a lot, the rubric needs to be tightened.

## The final score of a model

Both layers give a score from 0 to 100. The final score is **70% reading and 30% rules**
(decided on 2 December 2026). Reading counts for more because it judges whether the enrichment makes
sense, while the rules mostly pass 94% to 100% and do not separate the models much.
Both layer scores are also reported on their own.
