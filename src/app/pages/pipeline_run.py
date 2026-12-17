"""The pipeline page: the latest run of the single pipeline command (python -m src.pipeline), step by step.

It reads output/pipeline_run/report.json, which the pipeline saves after every change, so the page
shows a run while it goes (it reloads itself every 15 seconds until the run ends). Each step says
whether it ran here or used the committed result of a GPU layer, and how its output compares with the
published one.
"""

from src.app.judge import ROOT
from src.app.layout import esc, page, section, table, tile
from src.pipeline.report import read_report

RUN_DIR = ROOT / "output" / "pipeline_run"
RELOAD_SECONDS = 15
HOW_NAME = {"run": "run here", "reused": "committed result (GPU layer)"}
STATE_NAME = {"running": "Running", "finished": "Finished", "failed": "Stopped with an error",
              "stopped": "Stopped"}


def seconds_text(seconds):
    """12.3 -> '12 s', 754 -> '12 min 34 s', None -> ''."""
    if seconds is None:
        return ""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {rest} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min"


def no_run_section():
    """What to do when no run has been made yet."""
    commands = ('<pre class="command">docker compose up --build                       # the pipeline and this site, in Docker\n'
                "python -m src.pipeline                          # or without Docker (needs Chroma and Qdrant running)\n"
                "python -m src.pipeline --sources md --questions 100   # a shorter run</pre>")
    return section("No pipeline run yet",
                   "The other pages show the published results, read from the committed files. A pipeline run "
                   "makes every layer's output again from the benchmark files and compares it with them.",
                   commands)


def summary_section(report):
    """The run's state and options in four tiles."""
    options = report.get("options", {})
    steps = report.get("steps", [])
    done = sum(1 for s in steps if s["status"] == "done")
    finished = report.get("finished") or "still running"
    tiles = [
        tile(STATE_NAME.get(report.get("state"), report.get("state", "")), "state of the run",
             f"started {report.get('started', '')}, ended {finished}"),
        tile(f"{done} of {len(steps)}", "steps done", "a done step is skipped when the same command runs again"),
        tile(", ".join(options.get("sources", [])), "sources", "md, docx, pymupdf, docling"),
        tile(str(options.get("questions", "")), "questions searched", "all = the 1,071 benchmark questions"),
    ]
    return section("What this run did, layer by layer",
                   "Every layer that can run on this machine ran again from the benchmark files into its own "
                   "folder (output/pipeline_run/), and was compared with the published results.",
                   '<div class="tiles">' + "".join(tiles) + "</div>" + steps_table(steps))


def steps_table(steps):
    """One row per step: what it is, how it ran, its state, its time and what it found."""
    rows = []
    for step in steps:
        found = "; ".join(result["summary"] for result in step.get("results", []))
        if step["status"] in ("failed", "not run", "stopped"):
            found = step.get("note", "")
        elif step["how"] == "reused" and step["status"] == "done":
            found = "not run here: it needs a GPU cluster (why: below)"
        rows.append([str(step["layer"]), step["title"], HOW_NAME.get(step["how"], step["how"]), step["status"],
                     seconds_text(step.get("seconds")), found])
    return table(["Layer", "Step", "How", "Status", "Time", "What it found"], rows, numeric_from=9)


def results_sections(steps):
    """The comparison tables of each step that has them."""
    parts = []
    for step in steps:
        for result in step.get("results", []):
            if not result.get("rows"):
                continue
            parts.append(section(f"Layer {step['layer']}, {step['title'].lower()}: {result['title'].lower()}",
                                 esc(result["summary"]),
                                 table(result["head"], [[str(cell) for cell in row] for row in result["rows"]])))
    return "".join(parts)


def gpu_section(steps):
    """Why the two GPU layers are not run, in the pipeline's own words."""
    items = [f"<li><b>Layer {step['layer']}, {esc(step['title'].lower())}.</b> {esc(step['note'])}</li>"
             for step in steps if step["how"] == "reused" and step.get("note")]
    if not items:
        return ""
    return section("Two layers need a GPU cluster, so a run uses their committed results",
                   "A RAG pipeline is a chain: each layer reads the output of the one before it. Two links of the "
                   "chain ran on the university's Slurm cluster, so one command on one machine cannot make them "
                   "again.", f'<ul class="steps">{"".join(items)}</ul>')


def build(results, run_dir=RUN_DIR):
    """The whole page. results (the published results) is not used: this page reads the run's report."""
    report = read_report(run_dir)
    lede = ("The single command <code>python -m src.pipeline</code> (or <code>docker compose up --build</code>) "
            "runs every layer again in order and compares each output with the published one. This page shows "
            "its latest run.")
    if report is None:
        return page("/pipeline", "Pipeline run", "Pipeline", "The pipeline, run again", lede, no_run_section())
    steps = report.get("steps", [])
    body = summary_section(report) + gpu_section(steps) + results_sections(steps)
    reload_seconds = RELOAD_SECONDS if report.get("state") == "running" else None
    return page("/pipeline", "Pipeline run", "Pipeline", "The pipeline, run again", lede, body,
                reload_seconds=reload_seconds)
