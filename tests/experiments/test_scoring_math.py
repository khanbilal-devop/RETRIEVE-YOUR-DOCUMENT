"""Unit tests for the scoring math of the experiments: the authors' retrieval scores
(metrics.py), the answer-judge helpers (score_answers.py) and the completeness verdict (tally.py).
These need no committed data."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
JUDGE = ROOT / "experiments" / "answering" / "judge_answers"
AUTHORS = ROOT / "experiments" / "retrieval" / "compare_with_authors"
TALLY = ROOT / "experiments" / "retrieval" / "completeness" / "tally.py"

# The experiment scripts import their neighbours by file name, so put their folders on the path.
sys.path.insert(0, str(AUTHORS))
sys.path.insert(0, str(JUDGE))
import metrics          # noqa: E402
import score_answers    # noqa: E402


# ---------- metrics.scores ----------

def test_scores_first_chunk_relevant():
    # One expected passage, found at position 1: every score is 1, precision is 1 of 5.
    s = metrics.scores([True, False, False, False, False], expected=1, k=5)
    assert s == {"recall": 1.0, "precision": 0.2, "mrr": 1.0, "ndcg": 1.0}


def test_scores_nothing_relevant():
    s = metrics.scores([False] * 5, expected=2, k=5)
    assert s == {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}


def test_scores_relevant_at_position_three():
    # MRR is 1/3; NDCG is (1/log2(4)) / (1/log2(2)) = 0.5.
    s = metrics.scores([False, False, True, False, False], expected=1, k=5)
    assert s["mrr"] == pytest.approx(1 / 3)
    assert s["ndcg"] == pytest.approx(0.5)


def test_recall_is_capped_at_one():
    # Three relevant chunks for two expected passages: recall stays 1.
    s = metrics.scores([True, True, True, False, False], expected=2, k=5)
    assert s["recall"] == 1.0
    assert s["precision"] == pytest.approx(0.6)
    assert s["ndcg"] == pytest.approx(1.0)       # only the first 2 count, and both are at the top


def test_only_the_first_k_chunks_count():
    s = metrics.scores([False, False, True], expected=1, k=2)
    assert s == {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}


def test_no_expected_passages_gives_zero_recall():
    s = metrics.scores([True, False], expected=0, k=2)
    assert s["recall"] == 0.0
    assert s["ndcg"] == 0.0


# ---------- score_answers helpers ----------

def test_count_and_score():
    labels = {"q1": "correct", "q2": "partly", "q3": "wrong", "q4": "no_answer", "q5": "correct"}
    counts = score_answers.count(labels, ["q1", "q2", "q3", "q4", "q5"])
    assert counts == {"correct": 2, "partly": 1, "wrong": 1, "no_answer": 1, "score": 2.5}


def test_count_with_unknown_label_fails():
    with pytest.raises(KeyError):
        score_answers.count({"q1": "maybe"}, ["q1"])


def test_differences_of_equal_sets_is_zero():
    same = {"q1": "correct", "q2": "wrong", "q3": "partly"}
    assert score_answers.differences(same, same) == {"mean": 0.0, "low": 0.0, "high": 0.0}


def test_differences_mean_and_interval():
    first = {"q1": "correct", "q2": "correct", "q3": "correct", "q4": "wrong"}
    second = {"q1": "wrong", "q2": "wrong", "q3": "correct", "q4": "wrong"}
    d = score_answers.differences(first, second)
    assert d["mean"] == 50.0                       # gaps 100, 100, 0, 0
    assert 0.0 <= d["low"] <= d["mean"] <= d["high"] <= 100.0
    assert score_answers.differences(first, second) == d   # fixed seed: the same each run


def test_chunk_type_and_short_name():
    assert score_answers.chunk_type("plain_chunks_docx") == "plain"
    assert score_answers.chunk_type("chunks_with_path_filtered") == "with path"
    assert score_answers.chunk_type("enriched_chunks_filtered_reranked") == "enriched"
    assert score_answers.short_name("md/Qwen2.5-32B-Instruct/chunks_with_path_filtered") == "md, Qwen2.5-32B, with path"


def test_same_label_twice_counts_only_questions_judged_twice():
    copies = {
        "q1": [{"A": "correct", "B": "wrong"}, {"A": "correct", "B": "partly"}],
        "q2": [{"A": "wrong"}],
    }
    assert score_answers.same_label_twice(copies) == (1, 2)


# ---------- tally.py: the completeness verdict ----------

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def run_tally(tmp_path, labels):
    """Run a copy of tally.py on a made-up md_plain folder and return its results.json."""
    folder = tmp_path / "experiments" / "retrieval" / "completeness"
    folder.mkdir(parents=True)
    shutil.copy(TALLY, folder / "tally.py")
    questions = []
    for qid, facts in labels.items():
        questions.append({"id": qid, "company": "Acme", "type": "simple",
                          "supporting_facts": ["fact"] * len(facts)})
    write_json(tmp_path / "output" / "retrieval" / "md" / "plain_chunks_top5.json", {"questions": questions})
    write_json(folder / "md_plain" / "key.json", {"batches": [{"batch": 1, "new": list(labels), "repeat": []}]})
    write_json(folder / "md_plain" / "labels_1.json", labels)
    run = subprocess.run([sys.executable, str(folder / "tally.py"), "md_plain"],
                         capture_output=True, text=True, cwd=tmp_path)
    return run, folder / "md_plain" / "results.json"


def test_tally_verdicts(tmp_path):
    labels = {
        "q1": {"P1": "full", "P2": "full"},     # every passage found -> complete
        "q2": {"P1": "full", "P2": "none"},     # some found -> partial
        "q3": {"P1": "part"},                   # only part of it -> partial
        "q4": {"P1": "none", "P2": "none"},     # nothing found -> missing
    }
    run, results = run_tally(tmp_path, labels)
    assert run.returncode == 0, run.stderr
    assert "problems: 0" in run.stdout
    verdicts = json.loads(results.read_text())["questions"]
    assert verdicts == {"q1": "complete", "q2": "partial", "q3": "partial", "q4": "missing"}


def test_tally_reports_a_bad_label(tmp_path):
    run, _ = run_tally(tmp_path, {"q1": {"P1": "maybe"}})
    assert "problems: 1" in run.stdout
    assert "bad label" in run.stdout


def test_tally_rejects_an_unknown_source(tmp_path):
    run = subprocess.run([sys.executable, str(TALLY), "nope"], capture_output=True, text=True)
    assert run.returncode == 1
    assert "usage: tally.py" in run.stderr
