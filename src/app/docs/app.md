# The results page (`src/app/`)

One command shows the whole project's results on a local web page. Every layer's results are
committed, so the page only reads files; nothing is run again unless you ask for a fresh judge run.

## Run it

| What | Command |
|---|---|
| The page, with Docker | `docker compose up --build`, then open http://localhost:8000 |
| The page, without Docker | `python -m src.app` (from the project's `.venv`) |
| A fresh judge run, then the page | `docker compose run --rm --service-ports app --fresh-judge claude-sonnet-5-5 --questions 100` or `python -m src.app --fresh-judge <model> --questions <N or all>` |
| The judge models you can pick | `python -m src.app --list-judges` |

Options: `--fresh-judge MODEL`, `--questions N|all` (default 100), `--host` (default 127.0.0.1;
Docker uses 0.0.0.0), `--port` (default 8000), `--no-serve` (judge only), `--list-judges`.

Docker installs only `requirements-app.txt` (the `anthropic` package); the page itself uses Python's
standard library. `.dockerignore` lets in only the code of `src/app/` and the result files the page
reads, so the image is small (about 400 MB, most of it Python).

## What the page shows

All from committed files (`published.py`):

| Section | File |
|---|---|
| Answer scores of the 7 models, by chunk type and by format, the spreads and a judge check | `experiments/answering/judge_answers/seven_models.json` |
| Our retrieval next to the benchmark authors' (100 questions) | `experiments/retrieval/compare_with_authors/scores.json` |
| How often the top 5 chunks are complete (12 runs, 1,071 questions) | `experiments/retrieval/completeness/<run>/results.json` |
| The enrichment model choice (4 models, 50 chunks) | `experiments/enrichment/evaluation/final_scores.json` |
| Fresh judge runs | `output/judge_runs/<judge>/scores.json` |

The page is built again on every visit, so a run that finishes while the server is up shows after a reload.

## The fresh judge run (`judge.py`)

It judges the committed answers again with another judge model, so you can see whether the scores
hold with a different judge.

1. Questions: a fixed random sample (seed 5130) of `--questions` questions, or all 1,071.
2. For each question, the answers of all 84 answer sets are taken without their "(Sources: ...)" part.
   An answer that is only "I could not find the answer in the provided documents." gets `no_answer`
   without the judge. The same text from several sets is judged once. The texts are shuffled (a fixed
   order per question) and named a1, a2, ..., so the judge cannot tell which model wrote them.
   These are the helpers of `experiments/answering/judge_answers/make_answer_batches.py`.
3. The judge gets the rules of `judge_prompt.md` (the same label definitions and rules), one question
   at a time, and must reply in a fixed JSON shape (`REPLY_SCHEMA`): one label per answer id.
   A reply that is not usable is asked again once; after that the question is skipped and listed.
4. The labels are saved to `output/judge_runs/<judge>/labels.json` after every question. A second run
   with the same judge skips the questions already labelled, so a stopped run carries on.
5. `scores.json` compares the fresh labels with the published ones on the same questions: the score
   (correct + half of partly) for all answers, per model and per chunk type, and the share of answers
   that got the same label from both judges. The published labels are rebuilt the same way as
   `score_seven_models.py` builds them (`published_labels()`); a test checks they give the published scores.

### Judge models

| Option | How it is called | Needs |
|---|---|---|
| `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` | Anthropic's Messages API with a JSON-schema reply format. Opus and Sonnet ask for the server-side fallback (`fallbacks="default"`), so a refused question can be finished by another model; a refusal that is not rescued skips the question. | `ANTHROPIC_API_KEY`, or `ant auth login` outside Docker. Costs API money. |
| `ollama:<model>`, e.g. `ollama:qwen3:8b` | Ollama's `/api/chat` with the same JSON schema, temperature 0. | Ollama running (`ollama serve`) with the model pulled. `OLLAMA_HOST` sets the address (Docker uses `host.docker.internal:11434`). |

The published judge was Claude Sonnet run by hand, one Claude Code agent per batch of about 20
questions; a fresh run sends one question per request, so small differences are expected.
No person has checked either judge.

### Errors

Each stops with a message that says what to do: an unknown judge name, a missing or broken result
file, no answer sets, missing `anthropic` package, rejected credentials, an unknown model, no network,
Ollama not running or the model not pulled, and a port already in use.

## Tests (`tests/app/`)

| File | What it covers |
|---|---|
| `test_judge.py` | judge names, reading replies (good and bad), one question (merged copies, no_answer, retry, give up), a whole run with a stand-in judge (labels, scores, carrying on, a skipped question, missing files), the Claude call with a stand-in `anthropic` module (fallback, plain call, refusal, errors) and the Ollama call with a stand-in `urlopen` (request, unreachable, missing model) |
| `test_page_and_server.py` | every page section, a fresh run on the page, escaping, the server (page and 404), a port in use, and the command line (`--list-judges`, bad `--questions`, judge then serve, a bad judge, `--no-serve`) |
| `test_published_on_real_data.py` | the rebuilt labels cover 84 sets x 1,071 questions and give the published scores, the 12 completeness runs, the page from the real files, `.dockerignore` lets in every file the page reads, and the file errors (skips when the results are not there) |
