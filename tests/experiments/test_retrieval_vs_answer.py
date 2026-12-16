"""Tests for the retrieval-versus-answer experiment (experiments/answering/retrieval_vs_answer/score_by_verdict.py)
and for the label loader it shares with the results site (experiments/answering/judge_answers/judge_labels.py)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "experiments" / "answering" / "retrieval_vs_answer"
JUDGE = ROOT / "experiments" / "answering" / "judge_answers"
RESULTS = FOLDER / "results.json"
# The experiment scripts import their neighbours by file name, so put their folders on the path.
sys.path.insert(0, str(FOLDER))
sys.path.insert(0, str(JUDGE))
import judge_labels               # noqa: E402
import score_by_verdict as sv     # noqa: E402

STRONG_SET = "md/Qwen3-32B/plain_chunks_filtered"
WEAK_SET = "md/Qwen2.5-7B-Instruct/plain_chunks_filtered"
needs_results = pytest.mark.skipif(not RESULTS.exists() or not (JUDGE / "seven_models.json").exists(),
                                   reason="no judge results")


def test_names_of_an_answer_set():
    assert sv.model_of("md/Mistral-Small-3.2-24B-Instruct-2506/plain_chunks_filtered") == "Mistral 24B"
    assert sv.chunks_of("md/Qwen3-8B/chunks_with_path_filtered") == "with path"
    assert sv.chunks_of("docx/Qwen3-8B/enriched_chunks_docx_filtered_reranked") == "enriched"


def test_names_and_points_match_the_site():
    from src.app import published                 # the site shows these results with its own names
    assert sv.MODEL_NAMES == published.MODEL_NAMES
    assert sv.LABELS == published.LABELS and sv.POINTS == published.POINTS


def test_verdict_of_set_picks_the_matching_run():
    verdicts = {"pymupdf_path": {"q1": "partial"}, "md_plain": {"q1": "complete"}}
    assert sv.verdict_of_set("pdf_pymupdf/Qwen3-8B/chunks_with_path_pymupdf_filtered", verdicts) == {"q1": "partial"}
    assert sv.verdict_of_set(STRONG_SET, verdicts) == {"q1": "complete"}


def test_group_summary():
    group = sv.Group()
    for qid, label in [("q1", "correct"), ("q1", "partly"), ("q2", "wrong"), ("q2", "no_answer")]:
        group.add(qid, label)
    s = group.summary()
    assert s["answers"] == 4 and s["questions"] == 2
    assert s["score"] == 37.5
    assert s["shares"] == {"correct": 25.0, "partly": 25.0, "wrong": 25.0, "no_answer": 25.0}
    assert s["low"] <= s["score"] <= s["high"]


def test_empty_group():
    s = sv.Group().summary()
    assert s["score"] is None and s["answers"] == 0


def test_summary_without_interval():
    group = sv.Group()
    group.add("q1", "correct")
    s = group.summary(with_interval=False)
    assert s["score"] == 100.0 and s["low"] is None and s["high"] is None


def test_interval_of_identical_questions_is_a_point():
    assert sv.interval({"q1": [1.0], "q2": [1.0]}) == (100.0, 100.0)
    assert sv.interval({}) == (None, None)


def test_paired_gap_counts_only_complete_questions():
    labels = {STRONG_SET: {"q1": "correct", "q2": "correct", "q3": "correct"},
              WEAK_SET: {"q1": "wrong", "q2": "correct", "q3": "wrong"}}
    verdicts = {"md_plain": {"q1": "complete", "q2": "complete", "q3": "missing"}}
    gap = sv.paired_gap(labels, verdicts, "Qwen3-32B", "Qwen2.5-7B")
    assert gap["pairs"] == 2                      # q3 had no complete retrieval
    assert gap["gap"] == 50.0                     # (1 - 0 + 1 - 1) / 2
    reverse = sv.paired_gap(labels, verdicts, "Qwen2.5-7B", "Qwen3-32B")
    assert reverse["gap"] == -50.0


def test_paired_gap_needs_the_other_models_set():
    labels = {STRONG_SET: {"q1": "correct"}}
    with pytest.raises(ValueError, match="No answer set of Qwen2.5-7B"):
        sv.paired_gap(labels, {"md_plain": {"q1": "complete"}}, "Qwen3-32B", "Qwen2.5-7B")


def test_missing_completeness_file_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(sv, "COMPLETENESS", tmp_path)
    with pytest.raises(SystemExit, match="Missing file"):
        sv.read_verdicts()


def test_label_loader_names_a_missing_or_broken_file(tmp_path):
    with pytest.raises(SystemExit, match="Missing file"):
        judge_labels.read_json(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(SystemExit, match="not valid JSON"):
        judge_labels.read_json(bad)


@needs_results
def test_committed_results():
    joined = json.loads(RESULTS.read_text(encoding="utf-8"))
    total_answers = 0
    for chunks in sv.CHUNKS:
        block = joined["chunks"][chunks]
        share = 0.0
        for verdict in sv.VERDICTS:
            s = block["verdicts"][verdict]
            total_answers += s["answers"]
            share += s["question_share"]
            assert abs(sum(s["shares"].values()) - 100) < 0.3
            assert s["low"] <= s["score"] <= s["high"]
        assert abs(share - 100) < 0.3
        # Complete retrieval gives far better answers than missing retrieval, for every chunk type.
        assert block["verdicts"]["complete"]["score"] > block["verdicts"]["missing"]["score"] + 50
    assert total_answers == joined["all_answers"] == 84 * 1071
    assert 0 < joined["complete_answers"] < total_answers
    for pair in joined["same_chunk_gaps"]:
        gap = pair["all"]
        assert gap["low"] <= gap["gap"] <= gap["high"]
        assert set(pair["by_chunks"]) == set(sv.CHUNKS)
    # Every curated example is shown: its retrieval was complete, and some models got it right, some not.
    assert [e["id"] for e in joined["examples"]] == [e["id"] for e in sv.EXAMPLES]
    for example in joined["examples"]:
        labels = [a["label"] for a in example["answers"]]
        assert "correct" in labels and len(labels) == 7 and set(labels) != {"correct"}
        assert example["chunks"] and all(c["text"] for c in example["chunks"])
    for s in joined["complete_by_type"].values():
        assert s["questions"] >= sv.MIN_TYPE_QUESTIONS
    for model in sv.MODELS:
        assert set(joined["model_by_verdict"][model]) == set(sv.VERDICTS)


@needs_results
def test_an_example_without_complete_retrieval_is_left_out():
    verdicts = sv.read_verdicts()
    first = sv.EXAMPLES[0]["id"]
    verdicts["md_enriched"] = dict(verdicts["md_enriched"], **{first: "partial"})
    shown = sv.examples(judge_labels.all_labels(), verdicts)
    assert first not in [e["id"] for e in shown]
