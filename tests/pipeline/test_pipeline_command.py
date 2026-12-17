"""Tests for the pipeline command itself (python -m src.pipeline): its options, the guard that keeps a
run away from the published results, carrying on after a stop, and what a failing step does.

The steps here are stand-ins that write a line or fail on purpose, so no layer is really run.
"""

import json
import sys

import pytest

from src.config.config import REPO_ROOT
from src.pipeline import __main__ as pipeline
from src.pipeline import steps as pipeline_steps
from src.pipeline.report import read_report
from src.pipeline.steps import Run, Step, StepFailed


def fake_steps(calls, fail_at=None):
    """Three stand-in steps; the one named fail_at fails."""
    def work_of(key):
        def work(run):
            calls.append(key)
            if key == fail_at:
                raise StepFailed(f"{key} broke on purpose")
            return [{"title": key, "summary": f"{key} made", "head": [], "rows": []}]
        return work
    return [Step(key, number, key.title(), "run", work_of(key)) for number, key in enumerate(["one", "two", "three"], 1)]


def a_run(tmp_path):
    (tmp_path / "logs").mkdir(exist_ok=True)
    return Run(run_dir=tmp_path, sources=["md"], questions="all", judge="", judge_questions="100")


# ============================================================================
# GROUP 1: the options
# ============================================================================


def test_the_defaults_are_every_source_and_question(monkeypatch):
    for name in ["PIPELINE_SOURCES", "PIPELINE_QUESTIONS", "PIPELINE_JUDGE"]:
        monkeypatch.delenv(name, raising=False)
    args = pipeline.read_args([])
    assert args.sources == ["md", "docx", "pymupdf", "docling"]
    assert (args.questions, args.judge, args.run_dir) == ("all", "", "output/pipeline_run")


def test_options_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("PIPELINE_SOURCES", "docx")
    monkeypatch.setenv("PIPELINE_QUESTIONS", "50")
    args = pipeline.read_args([])
    assert (args.sources, args.questions) == (["docx"], "50")
    assert pipeline.read_args(["--questions", "7"]).questions == "7"        # the command line wins


@pytest.mark.parametrize("option", [["--questions", "0"], ["--questions", "many"], ["--judge-questions", "-1"]])
def test_a_bad_number_stops_with_a_message(option, capsys):
    with pytest.raises(SystemExit):
        pipeline.read_args(option)
    assert "must be a number above 0 or 'all'" in capsys.readouterr().err


# ============================================================================
# GROUP 2: the run folder never touches the published results
# ============================================================================


@pytest.mark.parametrize("folder", [REPO_ROOT / "output", REPO_ROOT, REPO_ROOT / "output" / "answers",
                                    REPO_ROOT / "output" / "chunks" / "sub"])
def test_a_run_folder_on_the_published_results_is_refused(folder):
    with pytest.raises(SystemExit, match="choose"):
        pipeline.check_run_dir(folder)


def test_its_own_folder_is_accepted(tmp_path):
    pipeline.check_run_dir(REPO_ROOT / "output" / "pipeline_run")
    pipeline.check_run_dir(tmp_path / "run")


def test_restart_deletes_only_an_earlier_run(tmp_path):
    (tmp_path / "mine.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(SystemExit, match="not an earlier pipeline run"):
        pipeline.start_report(tmp_path, {}, fake_steps([]), restart=True)
    assert (tmp_path / "mine.txt").exists()


def test_a_run_folder_made_with_other_options_is_not_mixed_in(tmp_path):
    steps = fake_steps([])
    report = pipeline.start_report(tmp_path, {"sources": ["md"]}, steps, restart=False)
    pipeline.save_report(tmp_path, report)
    with pytest.raises(SystemExit, match="other options"):
        pipeline.start_report(tmp_path, {"sources": ["docx"]}, steps, restart=False)
    # --restart starts that folder again.
    fresh = pipeline.start_report(tmp_path, {"sources": ["docx"]}, steps, restart=True)
    assert fresh["options"] == {"sources": ["docx"]}


# ============================================================================
# GROUP 3: running the steps
# ============================================================================


def test_every_step_runs_in_order_and_the_report_says_done(tmp_path):
    calls = []
    steps = fake_steps(calls)
    report = pipeline.start_report(tmp_path, {}, steps, restart=False)
    assert pipeline.run_steps(a_run(tmp_path), report, steps) is True
    assert calls == ["one", "two", "three"]
    saved = read_report(tmp_path)
    assert saved["state"] == "finished" and saved["finished"]
    assert [s["status"] for s in saved["steps"]] == ["done"] * 3
    assert saved["steps"][0]["results"][0]["summary"] == "one made"
    assert saved["steps"][0]["log"] == "logs/one.log"


def test_a_failing_step_stops_the_rest_and_a_second_run_carries_on(tmp_path, capsys):
    calls = []
    report = pipeline.start_report(tmp_path, {}, fake_steps(calls, fail_at="two"), restart=False)
    assert pipeline.run_steps(a_run(tmp_path), report, fake_steps(calls, fail_at="two")) is False
    saved = read_report(tmp_path)
    assert saved["state"] == "failed"
    assert [s["status"] for s in saved["steps"]] == ["done", "failed", "not run"]
    assert "two broke on purpose" in saved["steps"][1]["note"]
    assert "layer 2 (Two) failed" in capsys.readouterr().err

    # The same command again: the done step is skipped, the rest runs.
    calls.clear()
    steps = fake_steps(calls)
    report = pipeline.start_report(tmp_path, {}, steps, restart=False)
    assert pipeline.run_steps(a_run(tmp_path), report, steps) is True
    assert calls == ["two", "three"]
    assert "done in an earlier run, skipped" in capsys.readouterr().out


def test_main_runs_the_steps_and_returns_the_exit_code(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "all_steps", lambda: fake_steps(calls, fail_at="three"))
    monkeypatch.setattr(pipeline, "load_settings", lambda: [])
    assert pipeline.main(["--run-dir", str(tmp_path / "run"), "--sources", "md"]) == 1
    assert read_report(tmp_path / "run")["options"]["sources"] == ["md"]


def test_a_layer_command_that_fails_names_its_log(tmp_path):
    run = a_run(tmp_path)
    run.log_path = tmp_path / "logs" / "x.log"
    with pytest.raises(StepFailed, match="exit code 3; its messages are in"):
        run.command(["-c", "import sys; print('going'); sys.exit(3)"], fresh_output=False)
    assert "going" in run.log_path.read_text(encoding="utf-8")


def test_a_layer_command_writes_into_the_run_folder(tmp_path):
    run = a_run(tmp_path)
    run.questions = "20"
    run.log_path = tmp_path / "logs" / "x.log"
    run.command(["-c", "import os; print(os.environ['RUN_OUTPUT_DIR'], os.environ['QUESTION_LIMIT'])"])
    assert f"{tmp_path} 20" in run.log_path.read_text(encoding="utf-8")


def test_a_store_that_never_answers_stops_the_step(monkeypatch):
    monkeypatch.setattr(pipeline_steps, "SERVER_WAIT_SECONDS", 0)
    with pytest.raises(StepFailed, match="Qdrant does not answer at http://127.0.0.1:9/readyz"):
        pipeline_steps.wait_for("Qdrant", "http://127.0.0.1:9/readyz")


def test_ctrl_c_marks_the_step_stopped_and_the_next_run_carries_on(tmp_path, capsys):
    calls = []

    def interrupted(run):
        raise KeyboardInterrupt

    steps = fake_steps(calls)
    steps[1] = Step("two", 2, "Two", "run", interrupted)
    report = pipeline.start_report(tmp_path, {}, steps, restart=False)
    assert pipeline.run_steps(a_run(tmp_path), report, steps) is False
    saved = read_report(tmp_path)
    assert saved["state"] == "stopped"
    assert [s["status"] for s in saved["steps"]] == ["done", "stopped", "waiting"]
    assert "the same command carries on" in capsys.readouterr().err
    # SIGTERM (docker compose down) is turned into the same stop.
    with pytest.raises(KeyboardInterrupt):
        pipeline.stop_on_terminate(15, None)


def test_an_unexpected_error_in_a_step_is_named_in_the_report(tmp_path):
    def broken(run):
        raise KeyError("questions")

    steps = [Step("one", 1, "One", "run", broken)]
    report = pipeline.start_report(tmp_path, {}, steps, restart=False)
    assert pipeline.run_steps(a_run(tmp_path), report, steps) is False
    assert read_report(tmp_path)["steps"][0]["note"] == "KeyError: 'questions'"
