"""Tests for the paired differences between options (src/app/gaps.py)."""

import pytest

from src.app import gaps
from src.app.published import SEVEN_MODELS, read_json

PLAIN = "md/Qwen3-8B/plain_chunks_filtered"
PATH = "md/Qwen3-8B/chunks_with_path_filtered"
DOCX_PLAIN = "docx/Qwen2.5-7B-Instruct/plain_chunks_docx_filtered"


def test_names_of_an_answer_set():
    assert gaps.format_of("pdf_docling/Qwen3-8B/plain_chunks_docling_filtered") == "pdf_docling"
    labels = {PLAIN: {}, PATH: {}, DOCX_PLAIN: {}}
    assert gaps.sets_where(labels, chunks="plain") == [DOCX_PLAIN, PLAIN]
    assert gaps.sets_where(labels, model="Qwen3-8B", chunks="with path") == [PATH]
    assert gaps.sets_where(labels, format_name="docx") == [DOCX_PLAIN]


def test_gap_is_paired_by_question():
    labels = {PATH: {"q1": "correct", "q2": "partly"}, PLAIN: {"q1": "wrong", "q2": "partly"}}
    result = gaps.gap(labels, [PATH], [PLAIN])
    assert result["gap"] == 50.0                     # (1 - 0 + 0.5 - 0.5) / 2
    assert result["low"] <= result["gap"] <= result["high"]


def test_same_options_give_no_difference():
    labels = {PATH: {"q1": "correct", "q2": "wrong"}}
    assert gaps.gap(labels, [PATH], [PATH]) == {"gap": 0.0, "low": 0.0, "high": 0.0}


def test_interval_of_equal_values_is_a_point():
    assert gaps.interval([0.25, 0.25, 0.25]) == (25.0, 25.0)


def test_mean_score_and_best_and_worst():
    labels = {PLAIN: {"q1": "correct", "q2": "partly"}, DOCX_PLAIN: {"q1": "wrong", "q2": "no_answer"}}
    assert gaps.mean_score(labels, [PLAIN]) == 75.0
    assert gaps.best_and_worst(labels, ["md", "docx"], "format_name") == ("md", "docx")


@pytest.mark.skipif(not SEVEN_MODELS.exists(), reason="no judge results")
def test_on_the_committed_results():
    result = gaps.choice_gaps()
    published = read_json(SEVEN_MODELS)
    # The largest difference of each choice is the published spread.
    spreads = {"Chunk type": "chunk_type", "Model": "model", "Document format": "format"}
    for item in result["largest"]:
        assert item["gap"] == published["spreads"][spreads[item["choice"]]], item["choice"]
        assert item["low"] <= item["gap"] <= item["high"]
    # A model comparison worked out here gives exactly the published head-to-head numbers.
    labels = gaps.published_labels()
    mine = gaps.gap(labels, gaps.sets_where(labels, model="Qwen3-8B"), gaps.sets_where(labels, model="Qwen2.5-7B"))
    theirs = next(h for h in published["head_to_head"] if h["a"] == "Qwen3-8B" and h["b"] == "Qwen2.5-7B")
    assert (mine["gap"], mine["low"], mine["high"]) == (theirs["gap"], theirs["low"], theirs["high"])
    assert result["path_vs_plain"]["low"] > 20                  # the heading path helps a lot
    assert result["enriched_vs_path"]["low"] <= 0 <= result["enriched_vs_path"]["high"]   # enrichment: a tie
