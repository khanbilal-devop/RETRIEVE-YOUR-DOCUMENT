"""Tests for the work of each pipeline step (src/pipeline/steps.py), for getting the benchmark and the
models (prepare.py), and for the evaluation step (evaluation.py).

A stand-in run records the commands a step would start instead of starting them, so no layer, model
or server is needed; the comparisons read small made-up files.
"""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from src.pipeline import evaluation, prepare, steps
from src.pipeline.steps import Run


class RecordingRun(Run):
    """A run that writes down each command instead of starting it."""

    def __init__(self, run_dir, sources=("md",), judge=""):
        super().__init__(run_dir=run_dir, sources=list(sources), questions="all", judge=judge, judge_questions="5")
        self.log_path = run_dir / "log.txt"
        self.commands = []

    def command(self, arguments, fresh_output=True):
        self.commands.append((" ".join(arguments), fresh_output))


@pytest.fixture
def published(tmp_path, monkeypatch):
    """An empty stand-in for output/, so a step compares with it, not with the real results."""
    folder = tmp_path / "published"
    (folder / "enriched_chunks" / "Acme").mkdir(parents=True)
    (folder / "enriched_chunks" / "Acme" / "chunks.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(steps, "PUBLISHED", folder)
    return folder


def test_each_layer_step_starts_its_own_runner_for_every_source(tmp_path, published):
    run = RecordingRun(tmp_path / "run", sources=["md", "docling"])
    (tmp_path / "run").mkdir()
    steps.get_dataset(run)
    steps.get_models(run)
    steps.ingestion(run)
    steps.parsing(run)
    steps.chunking(run)
    steps.embedding(run)
    commands = [command for command, _ in run.commands]
    assert commands == [
        "-m src.pipeline.prepare dataset", "-m src.pipeline.prepare models",
        "-m src.ingestion.runner",
        "-m src.parsing.runner --source md", "-m src.parsing.runner --source pdf_docling",
        "-m src.chunking.runner",
        "-m src.embedding.runner --source md", "-m src.embedding.runner --source pdf/docling",
    ]
    # Getting the benchmark and the models is not a layer: it does not write into the run folder.
    assert [fresh for _, fresh in run.commands[:2]] == [False, False]


def test_the_layer_steps_return_their_comparisons(tmp_path, published):
    run = RecordingRun(tmp_path / "run")
    assert steps.ingestion(run)[0]["title"] == "Registry (accepted documents)"
    assert steps.parsing(run)[0]["title"] == "Parsed documents"
    assert steps.chunking(run)[0]["title"] == "Chunks"
    assert steps.embedding(run)[0]["title"] == "Vectors"


def test_retrieval_searches_every_chunk_type_of_every_source(tmp_path, published):
    run = RecordingRun(tmp_path / "run", sources=["md", "docx"])
    results = steps.retrieval(run)
    commands = [command for command, _ in run.commands]
    assert commands == [
        "-m src.retrieval.plain.retrieve_top5 plain_chunks", "-m src.retrieval.plain.retrieve_top5 plain_chunks_docx",
        "-m src.retrieval.with_path.retrieve_top5 chunks_with_path",
        "-m src.retrieval.with_path.retrieve_top5 chunks_with_path_docx",
        "-m src.retrieval.enriched.retrieve_top50 enriched_chunks", "-m src.retrieval.enriched.rerank_top5 enriched_chunks",
        "-m src.retrieval.enriched.retrieve_top50 enriched_chunks_docx",
        "-m src.retrieval.enriched.rerank_top5 enriched_chunks_docx",
    ]
    assert [r["title"].split(":")[0] for r in results] == ["plain", "with_path", "enriched"]


def test_indexing_waits_for_both_stores_then_loads_each_source(tmp_path, published, monkeypatch):
    asked = []
    monkeypatch.setattr(steps, "wait_for", lambda name, url: asked.append(name))
    run = RecordingRun(tmp_path / "run", sources=["pymupdf"])
    assert steps.indexing(run) == []
    assert asked == ["Chroma", "Qdrant"]
    assert run.commands == [("-m src.indexing.runner --source pdf/pymupdf", True)]


def test_wait_for_returns_once_the_server_answers(monkeypatch):
    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(steps.urllib.request, "urlopen", lambda url, timeout: Reply())
    steps.wait_for("Chroma", "http://chroma:8000/api/v2/heartbeat")


def test_the_gpu_steps_say_why_and_enrichment_copies_the_committed_chunks(tmp_path, published, capsys):
    run = RecordingRun(tmp_path / "run")
    (tmp_path / "run" / "enriched_chunks").mkdir(parents=True)
    (tmp_path / "run" / "enriched_chunks" / "old.json").write_text("[]", encoding="utf-8")
    assert steps.enrichment(run) == [] and steps.answering(run) == []
    assert (tmp_path / "run" / "enriched_chunks" / "Acme" / "chunks.json").is_file()
    assert not (tmp_path / "run" / "enriched_chunks" / "old.json").exists()      # copied fresh
    out = capsys.readouterr().out
    assert "H200" in out and "7 answer models" in out
    assert run.commands == []                                                     # nothing was started


def test_evaluation_re_scores_and_judges_only_when_asked(tmp_path, monkeypatch):
    summary = {"title": "Scores from the judge's labels", "summary": "20 of 20", "head": [], "rows": []}
    monkeypatch.setattr(steps, "evaluate", lambda work_dir, log: (summary, True))
    run = RecordingRun(tmp_path)
    assert steps.evaluation(run) == [summary] and run.commands == []
    judged = RecordingRun(tmp_path, judge="claude-haiku-5-5")
    results = steps.evaluation(judged)
    assert judged.commands == [("-m src.app --fresh-judge claude-haiku-5-5 --questions 5 --no-serve", False)]
    assert results[1]["title"] == "Fresh judge run"


# ============================================================================
# The evaluation step and getting the benchmark and the models
# ============================================================================


def test_evaluate_runs_the_scripts_on_a_copy_and_compares(tmp_path, monkeypatch):
    # Two of the real scripts: one gives back its committed file, the other is made to fail.
    keep = [(command, outputs) for command, outputs in evaluation.SCRIPTS
            if command[0].endswith(("final_score.py", "score_rules.py"))]
    monkeypatch.setattr(evaluation, "SCRIPTS", keep)
    real_run = evaluation.run_script
    monkeypatch.setattr(evaluation, "run_script", lambda work, command, outputs, log:
                        ("failed", 0) if command[0].endswith("score_rules.py") else real_run(work, command, outputs, log))
    with open(tmp_path / "log.txt", "w", encoding="utf-8") as log:
        result, all_same = evaluation.evaluate(tmp_path / "work", log)
    assert not all_same
    assert result["summary"].startswith("1 of 2 scoring scripts gave back the published scores exactly")
    assert [row[2] for row in result["rows"]] == ["failed", "same"]
    assert (tmp_path / "work" / "output").is_symlink()                     # the results are linked, not copied


def test_a_script_whose_file_differs_is_reported(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "writer.py").write_text(
        "open('experiments/enrichment/evaluation/final_scores.json', 'w').write('{}')\n", encoding="utf-8")
    (tmp_path / "experiments" / "enrichment" / "evaluation").mkdir(parents=True)
    with open(tmp_path / "log.txt", "w", encoding="utf-8") as log:
        status = evaluation.run_script(tmp_path, ["experiments/writer.py"],
                                       ["experiments/enrichment/evaluation/final_scores.json"], log)
    assert status == ("different", 0)


def test_the_benchmark_is_cloned_at_its_commit(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(prepare, "INPUT_DIR", tmp_path / "input")
    monkeypatch.setattr(prepare, "path_setting", lambda config, key: tmp_path / "input" / "datasets")
    monkeypatch.setattr(prepare.subprocess, "run", lambda command: commands.append(command) or SimpleNamespace(returncode=0))
    assert prepare.get_dataset() == 0
    assert commands[0][:3] == ["git", "clone", "--quiet"]
    assert commands[1][-1] == prepare.DATASET_COMMIT


@pytest.mark.parametrize("problem, message", [("no git", "git is not installed"), ("offline", "failed")])
def test_a_clone_that_cannot_run_says_why(tmp_path, monkeypatch, capsys, problem, message):
    def fake_run(command):
        if problem == "no git":
            raise FileNotFoundError("git")
        return SimpleNamespace(returncode=128)

    monkeypatch.setattr(prepare, "INPUT_DIR", tmp_path / "input")
    monkeypatch.setattr(prepare, "path_setting", lambda config, key: tmp_path / "input" / "datasets")
    monkeypatch.setattr(prepare.subprocess, "run", fake_run)
    assert prepare.get_dataset() == 1
    assert message in capsys.readouterr().err


def fake_hub(monkeypatch, have, fail_download=False):
    """A stand-in huggingface_hub: the models in `have` are there already."""
    downloads = []

    def snapshot_download(name, revision, allow_patterns, local_files_only=False):
        if local_files_only and name not in have:
            raise FileNotFoundError(name)
        if not local_files_only:
            if fail_download:
                raise ConnectionError("offline")
            downloads.append((name, revision))
        return "folder"

    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("HF_HOME", "before")              # set here so the test puts it back afterwards
    return downloads


def test_models_already_there_are_not_downloaded(monkeypatch, capsys):
    downloads = fake_hub(monkeypatch, have={"BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"})
    monkeypatch.setattr("src.indexing.load_qdrant.load_bm25_model", lambda: "bm25")
    assert prepare.get_models() == 0
    assert downloads == []
    assert "BM25 is ready" in capsys.readouterr().out


def test_a_missing_model_is_downloaded_at_its_commit(monkeypatch):
    downloads = fake_hub(monkeypatch, have={"BAAI/bge-m3"})
    monkeypatch.setattr("src.indexing.load_qdrant.load_bm25_model", lambda: "bm25")
    assert prepare.main(["models"]) == 0
    assert downloads == [("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")]


def test_a_failed_download_names_the_model(monkeypatch, capsys):
    fake_hub(monkeypatch, have=set(), fail_download=True)
    assert prepare.get_models() == 1
    assert "could not download BAAI/bge-m3" in capsys.readouterr().err


def test_a_bm25_model_that_cannot_load_is_reported(monkeypatch, capsys):
    fake_hub(monkeypatch, have={"BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"})

    def broken():
        raise OSError("no network")

    monkeypatch.setattr("src.indexing.load_qdrant.load_bm25_model", broken)
    assert prepare.get_models() == 1
    assert "could not get the BM25 model" in capsys.readouterr().err


def test_the_dataset_task_is_started_by_name(monkeypatch):
    monkeypatch.setattr(prepare, "get_dataset", lambda: 7)
    assert prepare.main(["dataset"]) == 7



def test_wait_for_tries_again_until_the_server_answers(monkeypatch):
    tries = []

    def answer_on_the_second_try(url, timeout):
        tries.append(url)
        if len(tries) == 1:
            raise ConnectionError("not up yet")
        return open(__file__)                               # anything that can be used in a with block

    monkeypatch.setattr(steps.urllib.request, "urlopen", answer_on_the_second_try)
    monkeypatch.setattr(steps.time, "sleep", lambda seconds: None)
    steps.wait_for("Qdrant", "http://qdrant:6333/readyz")
    assert len(tries) == 2


def test_a_second_evaluation_starts_from_a_fresh_copy(tmp_path):
    work = evaluation.make_copy(tmp_path / "work")
    (work / "left_over.txt").write_text("old", encoding="utf-8")
    work = evaluation.make_copy(tmp_path / "work")
    assert not (work / "left_over.txt").exists()
    assert (work / "experiments").is_dir()
