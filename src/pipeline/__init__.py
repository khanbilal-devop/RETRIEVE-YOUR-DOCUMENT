"""One command for the whole pipeline: run every layer again, in order, from the benchmark files.

    python -m src.pipeline                          # all sources, all 1,071 questions (hours on a CPU)
    python -m src.pipeline --sources md --questions 100   # a short run
    docker compose up --build                       # the same in Docker, with the results site beside it

The run writes into its own folder (output/pipeline_run/ by default), never over the published
results in output/. After each layer it compares what it made with the published files and saves
the comparison in report.json; the results site shows it on its /pipeline page.

Two layers need a GPU cluster and cannot run here: enrichment (layer 4) and answering (layer 8).
The run takes their committed results instead and says so. The details are in docs/pipeline.md.

The parts:
- sources.py     the four sources, and the name each layer gives them
- prepare.py     get the benchmark and the models (run as its own process)
- steps.py       what each step does, in order
- compare.py     a fresh result against the published one
- evaluation.py  the scoring scripts, re-run on a copy of experiments/
- report.py      report.json: the state of every step
- __main__.py    the command line, and the loop that runs the steps
"""
