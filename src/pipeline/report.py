"""report.json: the state of a pipeline run, saved after every change so a page can show it live.

    {"state": "running" | "finished" | "failed" | "stopped", "started": ..., "finished": ...,
     "options": {"sources": [...], "questions": "all" or a number, "judge": ...},
     "steps": [{"key", "layer", "title", "how", "status", "seconds", "note", "log", "results"}, ...]}

how     run (this run does the work) or reused (a GPU layer: the committed result is used)
status  waiting, running, done, failed, stopped (Ctrl+C or docker compose down), or not run (an earlier
        step failed)
results what the step made, compared with the published files: a list of
        {"title", "summary", "head": [...], "rows": [[...], ...]}
"""

import json
import time
from pathlib import Path

REPORT_NAME = "report.json"


def now():
    """The time as text, with its time zone (Docker runs in UTC): 2026-12-16 14:05:09 EST."""
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def new_report(options, steps):
    """A report for a new run: every step waiting."""
    return {
        "state": "running",
        "started": now(),
        "finished": None,
        "options": options,
        "steps": [{"key": step.key, "layer": step.layer, "title": step.title, "how": step.how,
                   "status": "waiting", "seconds": None, "note": "", "log": "", "results": []}
                  for step in steps],
    }


def read_report(run_dir):
    """The saved report of a run folder, or None if there is none (or it is broken)."""
    path = Path(run_dir) / REPORT_NAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def save_report(run_dir, report):
    """Write the report in one go (a temporary file, then a rename), so a reader never sees half of it."""
    path = Path(run_dir) / REPORT_NAME
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def step_entry(report, key):
    """The report entry of one step."""
    for entry in report["steps"]:
        if entry["key"] == key:
            return entry
    raise KeyError(f"the report has no step {key}")
