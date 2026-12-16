"""Tests for joining answers with their retrieval verdicts (src/app/retrieval_answers.py)."""

import pytest

from src.app import retrieval_answers as ra
from src.app.published import SEVEN_MODELS

STRONG_SET = "md/Qwen3-32B/plain_chunks_filtered"
WEAK_SET = "md/Qwen2.5-7B-Instruct/plain_chunks_filtered"


def test_verdict_of_set_picks_the_matching_run():
    verdicts = {"pymupdf_path": {"q1": "partial"}, "md_plain": {"q1": "complete"}}
    assert ra.verdict_of_set("pdf_pymupdf/Qwen3-8B/chunks_with_path_pymupdf_filtered", verdicts) == {"q1": "partial"}
    assert ra.verdict_of_set(STRONG_SET, verdicts) == {"q1": "complete"}


def test_group_summary():
    group = ra.Group()
    for qid, label in [("q1", "correct"), ("q1", "partly"), ("q2", "wrong"), ("q2", "no_answer")]:
        group.add(qid, label)
    s = group.summary()
    assert s["answers"] == 4 and s["questions"] == 2
    assert s["score"] == 37.5
    assert s["shares"] == {"correct": 25.0, "partly": 25.0, "wrong": 25.0, "no_answer": 25.0}
    assert s["low"] <= s["score"] <= s["high"]


def test_empty_group():
    s = ra.Group().summary()
    assert s["score"] is None and s["answers"] == 0


def test_summary_without_interval():
    group = ra.Group()
    group.add("q1", "correct")
    s = group.summary(with_interval=False)
    assert s["score"] == 100.0 and s["low"] is None and s["high"] is None


def test_interval_of_identical_questions_is_a_point():
    assert ra.interval({"q1": [1.0], "q2": [1.0]}) == (100.0, 100.0)
    assert ra.interval({}) == (None, None)


def test_paired_gap_counts_only_complete_questions():
    labels = {STRONG_SET: {"q1": "correct", "q2": "correct", "q3": "correct"},
              WEAK_SET: {"q1": "wrong", "q2": "correct", "q3": "wrong"}}
    verdicts = {"md_plain": {"q1": "complete", "q2": "complete", "q3": "missing"}}
    gap = ra.paired_gap(labels, verdicts, "Qwen3-32B", "Qwen2.5-7B")
    assert gap["pairs"] == 2                      # q3 had no complete retrieval
    assert gap["gap"] == 50.0                     # (1 - 0 + 1 - 1) / 2
    reverse = ra.paired_gap(labels, verdicts, "Qwen2.5-7B", "Qwen3-32B")
    assert reverse["gap"] == -50.0


def test_paired_gap_needs_the_other_models_set():
    labels = {STRONG_SET: {"q1": "correct"}}
    with pytest.raises(ValueError, match="No answer set of Qwen2.5-7B"):
        ra.paired_gap(labels, {"md_plain": {"q1": "complete"}}, "Qwen3-32B", "Qwen2.5-7B")


def test_missing_completeness_file_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(ra, "COMPLETENESS", tmp_path)
    with pytest.raises(SystemExit, match="Missing file"):
        ra.read_verdicts()


@pytest.mark.skipif(not SEVEN_MODELS.exists(), reason="no judge results")
def test_on_the_committed_results():
    joined = ra.retrieval_and_answers()
    total_answers = 0
    for chunks in ra.CHUNKS:
        block = joined["chunks"][chunks]
        share = 0.0
        for verdict in ra.VERDICTS:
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
        assert set(pair["by_chunks"]) == set(ra.CHUNKS)
    # Every curated example is shown: its retrieval was complete, and some models got it right, some not.
    assert [e["id"] for e in joined["examples"]] == [e["id"] for e in ra.EXAMPLES]
    for example in joined["examples"]:
        labels = [a["label"] for a in example["answers"]]
        assert "correct" in labels and len(labels) == 7 and set(labels) != {"correct"}
        assert example["chunks"] and all(c["text"] for c in example["chunks"])
    for s in joined["complete_by_type"].values():
        assert s["questions"] >= ra.MIN_TYPE_QUESTIONS
    for model in ra.MODELS:
        assert set(joined["model_by_verdict"][model]) == set(ra.VERDICTS)


@pytest.mark.skipif(not SEVEN_MODELS.exists(), reason="no judge results")
def test_an_example_without_complete_retrieval_is_left_out(monkeypatch):
    from src.app.published import published_labels
    verdicts = ra.read_verdicts()
    first = ra.EXAMPLES[0]["id"]
    verdicts["md_enriched"] = dict(verdicts["md_enriched"], **{first: "partial"})
    shown = ra.examples(published_labels(), verdicts)
    assert first not in [e["id"] for e in shown]
