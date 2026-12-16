"""Check the page's reading of the committed results (skips when they are not there)."""

import json
from pathlib import Path

import pytest

from src.app import published
from src.app.page import build_page

pytestmark = pytest.mark.skipif(not published.SEVEN_MODELS.exists(), reason="no judge results")
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def labels():
    return published.published_labels()


def test_every_answer_has_a_published_label(labels):
    assert len(labels) == 84
    for name, by_question in labels.items():
        assert len(by_question) == 1071, name
        assert set(by_question.values()) <= set(published.LABELS)


def test_rebuilt_labels_give_the_published_scores(labels):
    overall = published.read_json(published.SEVEN_MODELS)["overall"]
    for model in published.MODEL_NAMES.values():
        points = [published.POINTS[label] for name, qs in labels.items()
                  if published.model_of(name) == model for label in qs.values()]
        assert round(100 * sum(points) / len(points), 1) == overall[model]["score"], model


def test_completeness_summary_has_all_12_runs():
    rows = published.completeness_summary()
    assert len(rows) == 12
    for row in rows:
        assert row["n"] == 1071
        assert abs(row["complete"] + row["partial"] + row["missing"] - 100) < 0.2


def test_page_builds_from_the_committed_results():
    html = build_page(published.published_results())
    assert "77.8" in html and "Qwen3-32B" in html


def test_docker_image_gets_every_file_the_page_reads():
    ignore = (ROOT / ".dockerignore").read_text()
    for needed in ["output/answers/", "output/retrieval/md/enriched_chunks_reranked_top5.json",
                   "experiments/answering/judge_answers/", "experiments/retrieval/compare_with_authors/scores.json",
                   "experiments/retrieval/completeness/*/results.json",
                   "experiments/enrichment/evaluation/final_scores.json", "src/app/"]:
        assert "!" + needed in ignore, needed


def test_read_json_errors(tmp_path):
    with pytest.raises(SystemExit, match="Missing file"):
        published.read_json(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(SystemExit, match="not valid JSON"):
        published.read_json(bad)


def test_names_of_an_answer_set():
    assert published.model_of("md/Mistral-Small-3.2-24B-Instruct-2506/plain_chunks_filtered") == "Mistral 24B"
    assert published.chunks_of("md/Qwen3-8B/chunks_with_path_filtered") == "with path"
    assert published.chunks_of("md/Qwen3-8B/enriched_chunks_filtered_reranked") == "enriched"
