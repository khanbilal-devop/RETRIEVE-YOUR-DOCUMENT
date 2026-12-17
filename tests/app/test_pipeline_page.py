"""Tests for the Pipeline run page (src/app/pages/pipeline_run.py): no run yet, a run in progress
(the page reloads itself), a finished run with its comparison tables, and a failed run."""

from src.app.pages import pipeline_run
from src.pipeline.report import new_report, save_report
from src.pipeline.steps import all_steps


def report_with(tmp_path, state, statuses):
    """A saved report whose steps have these statuses (the rest waiting)."""
    report = new_report({"sources": ["md"], "questions": "100", "judge": "", "judge_questions": ""}, all_steps())
    report["state"] = state
    for entry, status in zip(report["steps"], statuses):
        entry["status"] = status
    return report


def test_without_a_run_the_page_says_how_to_start_one(tmp_path):
    html = pipeline_run.build({}, run_dir=tmp_path)
    assert "No pipeline run yet" in html
    assert "python -m src.pipeline" in html
    assert "http-equiv='refresh'" not in html


def test_a_run_in_progress_reloads_itself(tmp_path):
    save_report(tmp_path, report_with(tmp_path, "running", ["done", "running"]))
    html = pipeline_run.build({}, run_dir=tmp_path)
    assert "http-equiv='refresh' content='15'" in html
    assert "1 of 11" in html and "still running" in html


def test_a_finished_run_shows_its_comparisons_and_the_gpu_reasons(tmp_path):
    report = report_with(tmp_path, "finished", ["done"] * 11)
    chunking = report["steps"][4]
    chunking.update(seconds=754, results=[{"title": "Chunks", "summary": "234 of 234 files are the same",
                                           "head": ["Source", "Same"], "rows": [["md", 234]]}])
    report["steps"][5]["note"] = "Not run here: <GPU> needed"
    save_report(tmp_path, report)
    html = pipeline_run.build({}, run_dir=tmp_path)
    assert "http-equiv='refresh'" not in html
    assert "234 of 234 files are the same" in html and "12 min 34 s" in html
    assert "Layer 3, chunking: chunks" in html
    assert "committed result (GPU layer)" in html
    assert "not run here: it needs a GPU cluster" in html
    assert "Not run here: &lt;GPU&gt; needed" in html                # escaped


def test_a_failed_step_shows_why(tmp_path):
    report = report_with(tmp_path, "failed", ["done", "failed", "not run"])
    report["steps"][1]["note"] = "could not download BAAI/bge-m3"
    save_report(tmp_path, report)
    html = pipeline_run.build({}, run_dir=tmp_path)
    assert "Stopped with an error" in html
    assert "could not download BAAI/bge-m3" in html


def test_seconds_read_as_minutes_and_hours():
    assert pipeline_run.seconds_text(None) == ""
    assert pipeline_run.seconds_text(12.4) == "12 s"
    assert pipeline_run.seconds_text(3 * 3600 + 120) == "3 h 2 min"


def test_a_result_without_a_table_shows_only_its_summary(tmp_path):
    report = report_with(tmp_path, "finished", ["done"] * 11)
    report["steps"][-1]["results"] = [{"title": "Fresh judge run", "summary": "judged 5 questions again",
                                       "head": [], "rows": []}]
    save_report(tmp_path, report)
    html = pipeline_run.build({}, run_dir=tmp_path)
    assert "judged 5 questions again" in html                        # in the steps table
    assert "evaluation: fresh judge run" not in html                 # but no section of its own


def test_a_stopped_run_says_so(tmp_path):
    report = report_with(tmp_path, "stopped", ["done", "stopped"])
    report["steps"][1]["note"] = "stopped before it finished; the same command carries on from here"
    save_report(tmp_path, report)
    html = pipeline_run.build({}, run_dir=tmp_path)
    assert "Stopped" in html and "the same command carries on from here" in html
    assert "http-equiv='refresh'" not in html
