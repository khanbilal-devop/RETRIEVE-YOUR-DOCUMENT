"""The single command for the whole pipeline.

    python -m src.pipeline                                 all four sources, all 1,071 questions
    python -m src.pipeline --sources md --questions 100    a shorter run (one source, 100 questions)
    python -m src.pipeline --judge claude-sonnet-5-5       also judge the committed answers again (costs API money)
    python -m src.pipeline --restart                       start again from the first step

Every layer writes into the run folder (output/pipeline_run/), never over the published results.
A second run with the same options skips the steps that are done and goes on from where the last
one stopped. The exit code is 0 when every step worked, 1 when one failed (the message says which).
Options can also come from .env: PIPELINE_SOURCES, PIPELINE_QUESTIONS, PIPELINE_JUDGE.
"""

import argparse
import os
import shutil
import signal
import sys
import time
from pathlib import Path

from src.app.settings import load_settings
from src.config.config import REPO_ROOT, resolve_path
from src.pipeline.report import new_report, read_report, save_report, step_entry, now
from src.pipeline.sources import read_sources
from src.pipeline.steps import ANSWERING_REASON, ENRICHMENT_REASON, Run, StepFailed, all_steps

DEFAULT_RUN_DIR = "output/pipeline_run"


def read_args(argv=None):
    """The command-line options; each can also come from an environment variable (or .env)."""
    parser = argparse.ArgumentParser(prog="python -m src.pipeline",
                                     description="Run every layer of the pipeline again, in order.")
    parser.add_argument("--sources", default=os.environ.get("PIPELINE_SOURCES") or "all",
                        help="all, or some of md,docx,pymupdf,docling (default: PIPELINE_SOURCES, else all)")
    parser.add_argument("--questions", default=os.environ.get("PIPELINE_QUESTIONS") or "all",
                        help="how many benchmark questions retrieval searches: a number or all "
                             "(default: PIPELINE_QUESTIONS, else all 1,071)")
    parser.add_argument("--judge", default=os.environ.get("PIPELINE_JUDGE") or "",
                        help="also judge the committed answers again with this model (see python -m src.app "
                             "--list-judges); costs API money with a Claude judge (default: PIPELINE_JUDGE, else none)")
    parser.add_argument("--judge-questions", default=os.environ.get("JUDGE_QUESTIONS") or "100",
                        help="how many questions the judge run covers: a number or all (default 100)")
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR, help=f"where the run writes (default {DEFAULT_RUN_DIR})")
    parser.add_argument("--restart", action="store_true", help="delete the run folder first and start again")
    args = parser.parse_args(argv)

    args.sources = read_sources(args.sources)
    for name in ("questions", "judge_questions"):
        value = getattr(args, name)
        if value != "all" and not (value.isdigit() and int(value) > 0):
            parser.error(f"--{name.replace('_', '-')} must be a number above 0 or 'all', not {value!r}")
    return args


PUBLISHED_FOLDERS = ["registry", "parsed", "chunks", "enriched_chunks", "embeddings", "indexes", "retrieval",
                     "answers", "judge_runs"]


def check_run_dir(run_dir):
    """The run folder must be a folder of its own: not output/, not a folder above it, and not one of the
    published folders or inside one, so a run (or --restart) can never touch the published results."""
    output = (REPO_ROOT / "output").resolve()
    run_dir = run_dir.resolve()
    if run_dir == output or run_dir in output.parents:
        raise SystemExit(f"error: --run-dir {run_dir} holds the published results; choose a folder of its own")
    for name in PUBLISHED_FOLDERS:
        folder = output / name
        if run_dir == folder or folder in run_dir.parents:
            raise SystemExit(f"error: --run-dir {run_dir} is inside the published {folder}; choose another folder")


def start_report(run_dir, options, steps, restart):
    """The report to carry on with: the saved one if its options match, else a new one."""
    if restart and run_dir.exists():
        # Only a folder an earlier run made (it has a report) is deleted, never any other folder.
        if not (run_dir / "report.json").is_file() and any(run_dir.iterdir()):
            raise SystemExit(f"error: {run_dir} is not an earlier pipeline run (no report.json); "
                             "--restart deletes only those. Give another --run-dir.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    saved = read_report(run_dir)
    if saved and saved.get("options") != options:
        raise SystemExit(f"error: {run_dir} holds a run made with other options ({saved.get('options')}). "
                         "Add --restart to start again there, or give another --run-dir.")
    if saved and [entry["key"] for entry in saved["steps"]] == [step.key for step in steps]:
        saved["state"] = "running"
        saved["finished"] = None
        for entry in saved["steps"]:
            if entry["status"] != "done":
                entry.update(status="waiting", seconds=None, note="", results=[])
        return saved
    return new_report(options, steps)


def run_steps(run, report, steps):
    """Run the steps in order. A step done in an earlier run is skipped; a failed step stops the rest."""
    for step in steps:
        entry = step_entry(report, step.key)
        if entry["status"] == "done":
            print(f"\n== layer {step.layer}: {step.title}: done in an earlier run, skipped ==")
            continue
        print(f"\n== layer {step.layer}: {step.title} ==", flush=True)
        run.log_path = run.run_dir / "logs" / f"{step.key}.log"
        run.log_path.write_text("", encoding="utf-8")
        entry.update(status="running", log=run.log_path.relative_to(run.run_dir).as_posix())
        save_report(run.run_dir, report)
        start = time.time()
        try:
            results = step.work(run)
        except KeyboardInterrupt:
            # Ctrl+C, or docker compose down: the report says so, and the same command carries on.
            entry.update(status="stopped", seconds=round(time.time() - start, 1),
                         note="stopped before it finished; the same command carries on from here")
            report.update(state="stopped", finished=now())
            save_report(run.run_dir, report)
            print(f"\nstopped during layer {step.layer} ({step.title}); the same command carries on from there",
                  file=sys.stderr)
            return False
        except Exception as error:
            # A layer that failed (StepFailed), or anything unexpected: name it, and stop the later layers.
            message = str(error) if isinstance(error, StepFailed) else f"{type(error).__name__}: {error}"
            entry.update(status="failed", seconds=round(time.time() - start, 1), note=message)
            for later in report["steps"]:
                if later["status"] == "waiting":
                    later.update(status="not run", note=f"needs the {step.title.lower()} step, which failed")
            report.update(state="failed", finished=now())
            save_report(run.run_dir, report)
            print(f"\nerror: layer {step.layer} ({step.title}) failed: {message}", file=sys.stderr)
            return False
        note = {"enrichment": ENRICHMENT_REASON, "answering": ANSWERING_REASON}.get(step.key, "")
        entry.update(status="done", seconds=round(time.time() - start, 1), results=results, note=note)
        save_report(run.run_dir, report)
        for result in results:
            print(f"-> {result['title']}: {result['summary']}")
    report.update(state="finished", finished=now())
    save_report(run.run_dir, report)
    return True


def stop_on_terminate(signal_number, frame):
    """docker compose down sends SIGTERM: treat it like Ctrl+C, so the report records the stop."""
    raise KeyboardInterrupt


def main(argv=None):
    signal.signal(signal.SIGTERM, stop_on_terminate)
    load_settings()                                     # .env, if there is one (an environment variable wins)
    args = read_args(argv)
    run_dir = resolve_path(args.run_dir)
    check_run_dir(run_dir)
    options = {"sources": args.sources, "questions": args.questions, "judge": args.judge,
               "judge_questions": args.judge_questions if args.judge else ""}
    steps = all_steps()
    report = start_report(run_dir, options, steps, args.restart)
    save_report(run_dir, report)
    print(f"pipeline run in {run_dir}: sources {', '.join(args.sources)}, questions {args.questions}"
          + (f", judge {args.judge}" if args.judge else ""))
    run = Run(run_dir=run_dir, sources=args.sources, questions=args.questions, judge=args.judge,
              judge_questions=args.judge_questions)
    worked = run_steps(run, report, steps)
    print(f"\nreport: {Path(run_dir) / 'report.json'}   (the results site shows it on /pipeline)")
    return 0 if worked else 1


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
