"""Tests for the parts of the pipeline command (src/pipeline/): the source names, the report, the
comparisons with the published files, the scoring-script list, and getting the benchmark.

They use small made-up files in a temporary folder; none needs a model or a server.
"""

import json
import subprocess
import sys

import numpy as np
import pytest

from src.config.config import REPO_ROOT
from src.pipeline import compare, prepare
from src.pipeline.evaluation import SCRIPTS, run_script
from src.pipeline.report import new_report, read_report, save_report, step_entry
from src.pipeline.sources import ALL_SOURCES, read_sources
from src.pipeline.steps import all_steps


# ============================================================================
# GROUP 1: the sources
# ============================================================================


def test_all_means_the_four_sources():
    assert read_sources("all") == ["md", "docx", "pymupdf", "docling"] == ALL_SOURCES
    assert read_sources("") == ALL_SOURCES


def test_a_list_keeps_the_usual_order_and_each_source_once():
    assert read_sources("docling, md,md") == ["md", "docling"]


@pytest.mark.parametrize("text", ["pdf", "md,word", ",,"])
def test_an_unknown_source_stops_with_the_names_to_use(text):
    with pytest.raises(SystemExit, match="unknown source"):
        read_sources(text)


# ============================================================================
# GROUP 2: the report
# ============================================================================


def test_a_new_report_has_every_step_waiting_and_survives_a_save(tmp_path):
    steps = all_steps()
    report = new_report({"sources": ["md"]}, steps)
    assert [s["status"] for s in report["steps"]] == ["waiting"] * len(steps)
    save_report(tmp_path, report)
    assert read_report(tmp_path) == report
    assert not (tmp_path / "report.tmp").exists()                # written in one go
    assert step_entry(report, "parsing")["layer"] == 2


def test_the_gpu_layers_are_marked_reused():
    reused = [step.key for step in all_steps() if step.how == "reused"]
    assert reused == ["enrichment", "answering"]


def test_a_missing_or_broken_report_reads_as_none(tmp_path):
    assert read_report(tmp_path) is None
    (tmp_path / "report.json").write_text("{broken", encoding="utf-8")
    assert read_report(tmp_path) is None


def test_an_unknown_step_names_itself():
    with pytest.raises(KeyError, match="no step nope"):
        step_entry(new_report({}, all_steps()), "nope")


# ============================================================================
# GROUP 3: comparing with the published files
# ============================================================================


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_same_file_compares_the_data_not_the_spacing(tmp_path):
    write(tmp_path / "a.json", {"x": [1, 2]})
    (tmp_path / "b.json").write_text('{ "x": [1,2] }', encoding="utf-8")
    write(tmp_path / "c.json", {"x": [2, 1]})
    (tmp_path / "d.json").write_text("not json", encoding="utf-8")
    assert compare.same_file(tmp_path / "a.json", tmp_path / "b.json")
    assert not compare.same_file(tmp_path / "a.json", tmp_path / "c.json")
    assert not compare.same_file(tmp_path / "a.json", tmp_path / "d.json")


def test_jsonl_files_are_read_line_by_line(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"n": 1}\n\n{"n": 2}\n', encoding="utf-8")
    assert compare.read_json_any(tmp_path / "a.jsonl") == [{"n": 1}, {"n": 2}]


def test_documents_are_counted_same_different_missing_and_extra(tmp_path):
    published, made = tmp_path / "published", tmp_path / "made"
    write(published / "Acme/md/one.json", [1])
    write(published / "Acme/md/two.json", [2])
    write(published / "Acme/md/three.json", [3])
    write(published / "Acme/docx/one.json", [9])               # another source: not counted for md
    write(made / "Acme/md/one.json", [1])
    write(made / "Acme/md/two.json", [22])
    write(made / "Acme/md/four.json", [4])
    result = compare.documents_result("Chunks", published, made, ["md"])
    assert result["rows"] == [["md", 1, 1, 1, 1]]
    assert result["summary"].startswith("1 of 3 files are the same")
    assert "Acme/md/two.json" in result["summary"] and "three.json (not made)" in result["summary"]


def test_a_missing_folder_counts_every_file_as_not_made(tmp_path):
    write(tmp_path / "published/Acme/md/registry.jsonl", [])
    result = compare.registry_result(tmp_path / "published", tmp_path / "nothing", ["md", "pymupdf", "docling"])
    assert [row[0] for row in result["rows"]] == ["md", "pdf"]       # the two PDF sources share one registry
    assert result["rows"][0][3] == 1


def save_vectors(folder, ids, vectors):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    np.save(folder / "vectors.npy", np.array(vectors, dtype=np.float32))


def test_vectors_report_the_lowest_cosine(tmp_path):
    save_vectors(tmp_path / "published/plain_chunk/md", ["a", "b"], [[1, 0], [0, 1]])
    save_vectors(tmp_path / "made/plain_chunk/md", ["a", "b"], [[1, 0], [0.6, 0.8]])
    result = compare.vectors_result(tmp_path / "published", tmp_path / "made", ["plain_chunk"], ["md"])
    assert result["rows"] == [["plain_chunk/md", 2, "yes", "1 of 2", "0.800000"]]
    assert "lowest cosine similarity with a published vector is 0.800000" in result["summary"]


def test_vectors_of_other_chunks_or_none_at_all_are_named(tmp_path):
    save_vectors(tmp_path / "published/plain_chunk/md", ["a", "b"], [[1, 0], [0, 1]])
    save_vectors(tmp_path / "made/plain_chunk/md", ["b", "a"], [[0, 1], [1, 0]])
    result = compare.vectors_result(tmp_path / "published", tmp_path / "made", ["plain_chunk"], ["md", "docx"])
    assert result["rows"][0][2] == "no"
    assert "other chunks than the published vectors" in result["summary"]
    assert "plain_chunk/docx: no vectors to compare" in result["summary"]


def retrieval_file(path, found):
    write(path, {"questions": [{"id": qid, "retrieved": [{"chunk_id": c} for c in ids]} for qid, ids in found.items()]})


def test_retrieval_counts_questions_with_the_same_chunks(tmp_path):
    retrieval_file(tmp_path / "published/md/plain_chunks_top5.json",
                   {"q1": ["a", "b"], "q2": ["c", "d"], "q3": ["e", "f"]})
    retrieval_file(tmp_path / "made/md/plain_chunks_top5.json",
                   {"q1": ["a", "b"], "q2": ["d", "c"]})               # a shorter run: 2 questions
    result = compare.retrieval_result(tmp_path / "published", tmp_path / "made", ["md", "docx"],
                                      ["plain_chunks_top5.json"])
    assert result["rows"] == [["md/plain_chunks_top5.json", 2, "1", "2"], ["docx/plain_chunks_top5.json", 0, "-", "-"]]
    assert result["summary"].startswith("1 of 2 questions (50.0%) found the same top 5 chunks")
    assert "before reranking" not in result["summary"]


def test_the_top_50_list_is_counted_apart_from_the_top_5(tmp_path):
    for name, fresh in [("enriched_chunks_top50.json", ["b", "a"]), ("enriched_chunks_reranked_top5.json", ["a"])]:
        retrieval_file(tmp_path / "published/md" / name, {"q1": sorted(fresh)})
        retrieval_file(tmp_path / "made/md" / name, {"q1": fresh})
    result = compare.retrieval_result(tmp_path / "published", tmp_path / "made", ["md"],
                                      ["enriched_chunks_top50.json", "enriched_chunks_reranked_top5.json"])
    assert result["summary"].startswith("1 of 1 questions (100.0%) found the same top 5 chunks")
    assert "before reranking, 0 of 1 top-50 lists (0.0%) were in the same order" in result["summary"]


# ============================================================================
# GROUP 4: the scoring scripts and getting the benchmark
# ============================================================================


def test_every_scoring_script_and_its_output_is_committed():
    for command, outputs in SCRIPTS:
        assert (REPO_ROOT / command[0]).is_file(), command[0]
        for out in outputs:
            assert (REPO_ROOT / out).is_file(), out


def test_a_failing_script_is_reported_as_failed(tmp_path):
    (tmp_path / "broken.py").write_text("raise SystemExit('no labels')\n", encoding="utf-8")
    log_path = tmp_path / "log.txt"
    with open(log_path, "w", encoding="utf-8") as log:
        assert run_script(tmp_path, ["broken.py"], ["out.json"], log) == ("failed", 0)
    assert "no labels" in log_path.read_text(encoding="utf-8")


def test_the_dataset_is_not_cloned_again_when_it_is_there(capsys):
    if not (REPO_ROOT / "input" / "datasets").is_dir():
        pytest.skip("no input/datasets")
    assert prepare.get_dataset() == 0
    assert "already in" in capsys.readouterr().out


def test_an_input_folder_without_the_dataset_is_not_cloned_over(tmp_path, monkeypatch, capsys):
    (tmp_path / "input").mkdir()
    (tmp_path / "input" / "something.txt").write_text("mine", encoding="utf-8")
    monkeypatch.setattr(prepare, "INPUT_DIR", tmp_path / "input")
    monkeypatch.setattr(prepare, "path_setting", lambda config, key: tmp_path / "input" / "datasets")
    assert prepare.get_dataset() == 1
    assert "has no datasets/ folder" in capsys.readouterr().err


def test_prepare_without_a_known_task_shows_its_usage(capsys):
    assert prepare.main(["nothing"]) == 2
    assert "usage" in capsys.readouterr().err


def test_the_store_addresses_come_from_the_environment():
    # Docker runs Chroma and Qdrant in their own containers, so their address must be settable.
    code = ("from src.indexing import load_chroma, load_qdrant; from src.retrieval import common;"
            "print(load_chroma.CHROMA_HOST, load_chroma.CHROMA_PORT, common.CHROMA_HOST, load_qdrant.QDRANT_URL)")
    env = {"CHROMA_HOST": "chroma", "CHROMA_PORT": "8123", "QDRANT_URL": "http://qdrant:6333",
           "PATH": "/usr/bin:/bin"}
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    assert result.stdout.split() == ["chroma", "8123", "chroma", "http://qdrant:6333"], result.stderr[-500:]
