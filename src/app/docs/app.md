# The results site (`src/app/`)

One command shows the whole project's results as a small local website. Every layer's results are
committed, so the site only reads files; nothing is run again unless you ask for a fresh judge run.
The Pipeline run page shows the latest run of the single pipeline command (`python -m src.pipeline`,
see [src/pipeline/docs/pipeline.md](../../pipeline/docs/pipeline.md)), live while it goes.

## Run it

| What | Command |
|---|---|
| The whole pipeline and the site, with Docker | `docker compose up --build`, then open http://localhost:8000/pipeline |
| Only the site, with Docker | `docker compose up --build app`, then open http://localhost:8000 |
| The site, without Docker | `python -m src.app` (any Python 3.9 or newer; nothing to install) |
| A fresh judge run, then the site | `cp .env.example .env` and fill it in ([the settings file](#the-settings-file-env)), then `docker compose run --build --rm --service-ports app --fresh-judge` or `python -m src.app --fresh-judge` |
| The judge models you can pick | `python -m src.app --list-judges` |
| Check the port, then start Docker | `python3 -m src.app --check-port && docker compose up --build` |
| The site on another port | `APP_PORT=8003 docker compose up --build`, or `python -m src.app --port 8003` |

Options: `--fresh-judge [MODEL]` (without a model: `JUDGE_MODEL` from `.env`), `--questions N|all`
(default: `JUDGE_QUESTIONS` from `.env`, else 100), `--host` (default 127.0.0.1; Docker uses 0.0.0.0),
`--port` (default: `APP_PORT` from `.env`, else 8000), `--no-serve` (judge only), `--list-judges`,
`--check-port` (is the port free? then stop). A run without `--fresh-judge` never judges, even when
`.env` names a judge.

The site itself uses only Python's standard library. Without Docker, a Claude judge needs the
`anthropic` package: `pip install -r requirements-app.txt`. The Docker image is the whole project's
(every library of `requirements.lock`, so the pipeline runs in it too); `docker-compose.yml` mounts
`output/` into it read only, with `output/judge_runs/` writable for fresh judge runs.

### Port already in use

The site listens on port 8000, or on `APP_PORT` (from `.env` or the shell), or on `--port`.
Before it starts, and before a fresh judge run (so a taken port wastes no judging), `port_check.py`
checks the port: it is taken if something answers on `127.0.0.1` or `::1`, or if it cannot be taken
on all addresses. Then the run stops with a message that says so, how to find the program
(`lsof -nP -iTCP:<port> -sTCP:LISTEN`, `netstat -ano | findstr :<port>` on Windows, `docker compose ps`)
and the two fixes: stop that program, or use another port (`--port`, or `APP_PORT` with Docker).
`python -m src.app --check-port` runs only this check, so it can go first:
`python3 -m src.app --check-port && docker compose up --build`.

Docker itself notices a taken port only at the very end of `docker compose up --build`, after the
build and after it has made the container (left in the Created state):

| Who holds the port | Docker's error |
|---|---|
| another program | `ports are not available: exposing port TCP 0.0.0.0:8000 -> 127.0.0.1:0: listen tcp 0.0.0.0:8000: bind: address already in use` |
| another container (for example this site, started earlier) | `failed to set up container networking: driver failed programming external connectivity on endpoint ...: Bind for 0.0.0.0:8000 failed: port is already allocated` |

A 200 from `http://localhost:8000` does not prove that Docker serves the site: another program on
the port answers there just the same, and on a Mac a second server can even start on `127.0.0.1:8000`
while Docker holds `*:8000` (two listeners; `localhost` reaches one or the other). `docker compose ps`
shows whether this site's container is running and on which port. With `APP_PORT=8003`,
`docker-compose.yml` maps 8003 on the machine to 8003 in the container and the site listens there,
so the address it prints (`Results: http://localhost:8003`) is the one to open.

## The settings file (`.env`)

The site reads its port, a fresh judge run four more settings, and a pipeline run three more, from
`.env` at the top of the repository. It is git-ignored and left out of the Docker image (`.dockerignore` names it, with the data
files), so a key written in it stays on the machine. `.env.example` is the committed template, with
every line empty; `settings.py` reads the file when the command starts.

| Setting | What it is | Empty means |
|---|---|---|
| `APP_PORT` | the site's port on this machine, with or without Docker (`--port` wins) | 8000 |
| `JUDGE_MODEL` | the judge of `--fresh-judge` without a model: `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` or `ollama:<model>` | `--fresh-judge` needs a model after it |
| `JUDGE_QUESTIONS` | how many questions: a number or `all` | 100 |
| `ANTHROPIC_API_KEY` | the key of a Claude judge | the `ant auth login` sign-in (without Docker); with neither, the run stops with a message |
| `OLLAMA_HOST` | where Ollama runs | `http://localhost:11434` (Docker: `http://host.docker.internal:11434`) |
| `PIPELINE_SOURCES` | which sources a pipeline run covers: `all`, or some of `md,docx,pymupdf,docling` | all four |
| `PIPELINE_QUESTIONS` | how many questions a pipeline run's retrieval searches: a number or `all` | all 1,071 |
| `PIPELINE_JUDGE` | a judge model for the pipeline to judge the committed answers again at its end | no judge run |

- One `NAME=value` per line; blank lines and `#` comments are skipped, and quotes and `export ` are
  allowed. A line that is not `NAME=value` stops the run with its line number, without showing the
  line (it may hold a key); a name that is not one of the eight is named and left out.
- A variable already set in the environment wins over the file, and the command line
  (`--fresh-judge <model>`, `--questions N`) wins over both.
- No value is ever printed: a fresh run lists only the names it took from the file
  (`Settings from .env: JUDGE_MODEL, ANTHROPIC_API_KEY`).
- Docker: `docker compose` reads the same `.env` by itself and passes the settings into the
  containers that use them (`docker-compose.yml`), and maps `APP_PORT` on the machine to the same port inside.
  A sign-in made with `ant auth login` stays on the machine, so in Docker a Claude judge needs the
  key in `.env`. Inside the container `localhost` is the container, so leave `OLLAMA_HOST` empty
  for Ollama on the same machine; on Linux, start Ollama with `OLLAMA_HOST=0.0.0.0 ollama serve` so
  the container can reach it.

## What the site reads

All of it is committed, so a fresh clone runs the site with nothing else. It does not need `input/`,
`libraries/`, `output/indexes/`, any model or any vector store.

| Files | What they give |
|---|---|
| `output/answers/<format>/<model>/*_answers.json` (84 sets) | the answer texts, for a fresh judge run only |
| `output/retrieval/md/enriched_chunks_reranked_top5.json` | the questions and their supporting facts, for a fresh judge run only |
| `experiments/answering/judge_answers/round1/` to `round6/` (`key.json`, `labels_*.json`) | the published judge label of every answer |
| `experiments/answering/judge_answers/seven_models.json` | the published scores with their intervals, the head-to-head comparisons, the judge checks and the speeds |
| `experiments/answering/judge_answers/judge_labels.py`, `score_answers.py`, `make_answer_batches.py` | the judge's own helpers, imported to read the labels and to prepare a fresh run |
| `experiments/answering/retrieval_vs_answer/results.json` | the answers by retrieval verdict, the same-chunk model differences and the worked examples |
| `experiments/retrieval/completeness/<run>/results.json` (12 runs) | complete, partial or missing for every question and run |
| `experiments/retrieval/compare_with_authors/scores.json` | our retrieval next to the benchmark authors' |
| `experiments/enrichment/evaluation/final_scores.json` | the enrichment model choice |

A fresh judge run writes `labels.json` and `scores.json` to `output/judge_runs/<judge>/`.

## The pages

Each page opens with a headline that states its main finding, and each section's headline states
what its chart shows, so a reader who only reads the headlines still gets the results.

| Page | Address | What it shows | Read from |
|---|---|---|---|
| Overview | `/` | How far each choice moves the score (chunk type 26.0, model 8.3, format 3.6 points), four findings with their intervals, every model with every chunk type, the formats against Markdown, the pipeline | `seven_models.json`, `gaps.py` |
| Chunk types | `/chunks` | How often the top 5 held every fact (complete / partial / missing) per chunk type; the answer score for each verdict; why the chunk types differ (share × score); the answer labels for each verdict; complete retrieval per format; our retrieval next to the benchmark authors' | `retrieval_vs_answer/results.json`, completeness results, `compare_with_authors/scores.json` |
| Beyond retrieval | `/beyond` | Only the answers whose top 5 held every fact: each model's score, two models on the very same chunks, each model for partial and missing retrieval, the question types that stay hard, and 3 worked examples (the chunks the models read and all 7 answers) | `retrieval_vs_answer/results.json` |
| Models | `/models` | The ranking with 95% intervals, the 9 head-to-head comparisons, generation time against score, how each model's answers were labelled | `seven_models.json` |
| Judge | `/judge` | How stable the judge is, the four labels and their points, and the fresh judge runs next to the published judge (or how to start one) | `seven_models.json`, `output/judge_runs/<judge>/scores.json` |
| Method | `/method` | The nine layers, the 4 × 3 × 7 grid, how scores and intervals are worked out, the enrichment model choice, how to read the charts | `final_scores.json` |
| Pipeline run | `/pipeline` | The latest pipeline run step by step: which layer ran here and which used a committed GPU result (and why), its time, and how its output compares with the published files; it reloads every 15 seconds while the run goes (or says how to start one) | `output/pipeline_run/report.json` |

Every page is built again on each visit, so a fresh run that finishes while the server is up shows
on `/judge` after a reload. The paired differences (`gaps.py`) are worked out once when the server
starts (a few seconds) and kept in memory.

## Design choices

- **Results first.** Headlines are findings ("Four Qwen3 models tie at the top…"), not topics, and
  each page has one main chart near the top.
- **Same colour, same meaning, on every page.** Violet, orange and aqua are the three chunk types;
  green, amber, grey and red are the judge's labels (always with a symbol: ✓ ◐ – ✗); blue is our
  result when a chart has one series; grey is what we compare against (the authors' retrieval, the
  published judge). The colours come from a palette checked for colour blindness, and the site has
  a dark mode (it follows the system setting).
- **Uncertainty is always shown.** Scores and differences are dots with their 95% interval; a
  difference whose interval holds 0 is drawn as an open dot and called a tie.
- **Every chart has its numbers.** Hovering a row shows its numbers, and "Show the numbers" under a
  chart opens them as a table.
- **No JavaScript, nothing from the internet.** Charts are SVG drawn on the server (`charts.py`), so
  the site works offline and in any browser.

## The files

| File | What it does |
|---|---|
| `__main__.py` | the command line: options, the fresh judge run, then the server |
| `server.py` | Python's own web server; serves the pages of `pages/`, 404 for anything else |
| `published.py` | reads the committed results, and the published judge label of every answer (`published_labels()`, through `experiments/answering/judge_answers/judge_labels.py`) |
| `gaps.py` | paired differences between chunk types and between formats, with 95% intervals |
| `judge.py` | the fresh judge run (see below) |
| `settings.py` | reads `.env`, the settings of the site and of a fresh judge run, into the environment (see above) |
| `port_check.py` | is the site's port free? The check before the site starts, its message, and `--check-port` (see above) |
| `layout.py` | the frame of every page: styles (light and dark), the top bar, sections, figures, tables, number formats |
| `charts.py` | the SVG charts: bars, dots with intervals (forest plots), dumbbells, 100% stacked bars, small-multiple columns, scatter, heat tables, legends |
| `pages/` | one module per page (`overview.py`, `chunk_types.py`, `beyond_retrieval.py`, `models.py`, `judge_checks.py`, `method.py`, `pipeline_run.py`), names in `common.py`, and `PAGES` (address → page) in `__init__.py` |

## How retrieval guides the answer (`experiments/answering/retrieval_vs_answer/`)

This is an experiment of its own: `score_by_verdict.py` there writes `results.json`, and the site only
reads that file (the folder's README has the results). Each answer set was written from one retrieval
run (its format and chunk type), and the retrieval judge labelled every question of that run complete,
partial or missing (`experiments/retrieval/completeness/`). So every answer gets the verdict of its own
top 5 chunks. Then, from the published labels:

- **Per chunk type and verdict:** how many answers, the share of each label, and the score with a 95%
  interval (bootstrap over the questions, each draw scored over all its answers, 1,000 draws, seed 13).
  The share of questions per verdict is the average over the 4 formats.
- **Model x verdict:** each model's score for complete, partial and missing retrieval (per chunk type
  and all together).
- **Two models on the same chunks:** for three pairs (Qwen3-8B − Qwen2.5-7B, Qwen3-32B − Qwen2.5-32B,
  Qwen3-32B − Qwen3-8B), the difference on every (format, chunk type, question) where the retrieval
  was complete. Both models read the very same chunks there, so the difference is the model, not retrieval.
- **Complete retrieval only:** each model's score, and the score by question type (types with at
  least 20 questions).
- **Examples:** three chosen questions (`EXAMPLES`) where every model had complete chunks (Markdown,
  enriched) and the answers still differ, each with the chunks that hold the facts and a note on what
  it took. A question whose retrieval is not complete is left out.

## Differences between options (`gaps.py`)

Worked out like `experiments/answering/judge_answers/score_seven_models.py`: for every question, the
average points of option A's answer sets and of option B's; the difference is the mean over the 1,071
questions; the interval is a bootstrap over the questions (4,000 draws, seed 11). With the same draws
and seed a model comparison gives exactly the published head-to-head numbers (a test checks this).
It gives the path − plain and enriched − path differences, each format − Markdown, and each choice's
largest difference (its best option minus its worst, which are the published spreads).

## The fresh judge run (`judge.py`)

It judges the committed answers again with another judge model, so you can see whether the scores
hold with a different judge.

1. Questions: a fixed random sample (seed 5130) of `--questions` (or `JUDGE_QUESTIONS`) questions, or all 1,071.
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
| `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` | Anthropic's Messages API with a JSON-schema reply format. Opus and Sonnet ask for the server-side fallback (`fallbacks="default"`), so a refused question can be finished by another model; a refusal that is not rescued skips the question. | `ANTHROPIC_API_KEY` in `.env`, or `ant auth login` outside Docker. Costs API money. |
| `ollama:<model>`, e.g. `ollama:qwen3:8b` | Ollama's `/api/chat` with the same JSON schema, temperature 0. | Ollama running (`ollama serve`) with the model pulled. `OLLAMA_HOST` in `.env` sets the address; empty means this machine (Docker uses `host.docker.internal:11434`). |

The published judge was Claude Sonnet run by hand, one Claude Code agent per batch of about 20
questions; a fresh run sends one question per request, so small differences are expected.
No person has checked either judge.

### Errors

Each stops with a message that says what to do: an unknown judge name, `--fresh-judge` without a model
and no `JUDGE_MODEL`, a bad `--questions` or `JUDGE_QUESTIONS`, a line of `.env` that is not
`NAME=value` or a `.env` that is not UTF-8, a missing or broken result file, no answer sets, missing
`anthropic` package, no Anthropic key and no sign-in, a sign-in that cannot be used, rejected
credentials, an unknown model, any other error from Anthropic's API (for example too little credit),
no network, Ollama not running or the model not pulled, a bad `--port` or `APP_PORT`, and a port already in use
(with how to find the program and the two fixes). None of them shows a key. A fresh run's `scores.json`
that cannot be read (for example while it is being written) is left off `/judge` until it can.

## Tests (`tests/app/`)

| File | What it covers |
|---|---|
| `conftest.py` | a small made-up results dict that every page can be built from, and a guard that keeps this machine's `.env` and judge settings out of every test |
| `test_pages_and_server.py` | every page builds (one `<h1>`, the top bar links every page and marks the current one, every chart is well-formed SVG), unknown addresses, each page's key numbers, escaping, ties drawn as open dots, the examples, a fresh run on `/judge` (and a broken run file left out), the server (pages, query strings, 404), a port in use, the command line (`--list-judges`, bad `--questions`, judge then serve, a bad judge, `--no-serve`), the command line with `.env` (the model from `JUDGE_MODEL`, no model at all, the command line wins, `JUDGE_QUESTIONS` good and bad, a run without `--fresh-judge` never judges), the `.env` steps on `/judge`, and the port (`APP_PORT` and `--port`, bad values, `--check-port` free and taken, a taken port stops before a fresh judge run, `--no-serve` needs no free port, the server's message for a taken port), the server's own start (the address it prints, `localhost` for 0.0.0.0 and 127.0.0.1, a clean stop on Ctrl-C, a server that cannot start names its address), and the formats section left out without completeness results (and a missing completeness file skipped) |
| `test_charts_and_layout.py` | the scale, bar ends, every chart type is well-formed with tooltips and hover boxes, escaping, stacked parts (empty parts, widths), heat-table shades, legends, number formats (signs, real minus, ties), tables and the current link |
| `test_gaps.py` | answer-set names and filters, a paired difference, equal options, the interval, best and worst; on the real results: the largest differences equal the published spreads, a model comparison equals the published head-to-head numbers, path beats plain and enrichment ties |
| `test_judge.py` | judge names, reading replies (good and bad), one question (merged copies, no_answer, retry, give up), a whole run with a stand-in judge (labels, scores, carrying on, a skipped question, missing files), the Claude call with a stand-in `anthropic` module (fallback, plain call, refusal, errors, no key, a sign-in that cannot be used, other API errors, other type errors not hidden), the real `anthropic` package with no key (it stops with the message and sends nothing), and the Ollama call with a stand-in `urlopen` (request, an empty `OLLAMA_HOST`, unreachable, missing model, other errors); also a missing `anthropic` package (the install command), a Claude reply with no text (a skipped question), which judge a model name goes to, answer-set names, the score of no points, and that the batch helpers are the judge scripts' own |
| `test_pipeline_page.py` | the Pipeline run page: no run yet (how to start one), a run in progress reloads itself, a finished run with its comparison tables and why the GPU layers are not run (escaped), a failed step and its reason, a result with no table, times in seconds, minutes and hours |
| `test_settings.py` | reading `.env` (comments, quotes, `export`, inline comments, a byte-order mark), a bad line stops without showing it, a file that is not UTF-8, the environment wins, empty values, unknown names, a missing file; `.env.example` names every setting and holds no value, `.env` is git-ignored and kept out of the Docker image, `docker-compose.yml` passes every setting, and Docker uses `APP_PORT` on the machine and in the container (no fixed port in the Dockerfile) |
| `test_port_check.py` | with real sockets on spare ports: a listener on this machine and one on all addresses count as taken, a free port does not, the message (what is wrong, `lsof`, `docker compose ps`, both fixes), `check_port` stops or lets through, a port held but not listening counts as taken, and a machine without IPv6 is checked on IPv4 |
| `test_published_on_real_data.py` | the rebuilt labels cover 84 sets x 1,071 questions and give the published scores, the 12 completeness runs, every page from the real files, Docker gets every file the site reads (code and experiments in the image, `output/` mounted read only), and the file errors (skips when the results are not there) |

The tests of the retrieval-versus-answer experiment, and of the label loader the site shares with it, are in
`tests/experiments/test_retrieval_vs_answer.py`.
