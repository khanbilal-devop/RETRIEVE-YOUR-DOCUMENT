"""Check the page's reading of the committed results (skips when they are not there)."""

import json
from pathlib import Path

import pytest

from src.app import published
from src.app.pages import PAGES, render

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


def test_every_page_builds_from_the_committed_results():
    results = published.published_results()
    for path in PAGES:
        html = render(path, results)
        assert html.startswith("<!DOCTYPE html>"), path
    assert "77.8" in render("/models", results)                 # Qwen3-32B's published score
    assert "+25.7" in render("/", results)                      # the heading path over plain chunks


def test_docker_gets_every_file_the_page_reads():
    # The image holds the code and experiments/; the results in output/ are mounted from the machine,
    # read only, so the site in Docker reads the same files as without Docker.
    ignore = (ROOT / ".dockerignore").read_text().split()
    for kept in ["src/", "experiments/", "default.yaml"]:
        assert kept not in ignore, kept
    for left_out in ["output/", "input/", "libraries/", ".env"]:
        assert left_out in ignore, left_out
    compose = (ROOT / "docker-compose.yml").read_text()
    assert compose.count("./output:/app/output:ro") == 2                 # the site and the pipeline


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
