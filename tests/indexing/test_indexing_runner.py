"""Tests for src/indexing/runner.py. No server is needed: the loads are swapped for stand-ins."""

import pytest

from src.indexing import runner


def test_md_keeps_the_plain_names_and_the_others_add_their_source():
    assert runner.collection_name("plain_chunks", "md") == "plain_chunks"
    assert runner.collection_name("plain_chunks", "docx") == "plain_chunks_docx"
    assert runner.collection_name("enriched_chunks", "pdf/pymupdf") == "enriched_chunks_pymupdf"
    assert runner.collection_name("chunks_with_path", "pdf/docling") == "chunks_with_path_docling"


def test_the_plan_has_three_collections_per_source():
    loads = runner.plan(runner.STORES, ["md", "docx"])
    assert [(store, name) for store, name, _, _ in loads] == [
        ("chroma", "plain_chunks"), ("chroma", "chunks_with_path"), ("qdrant", "enriched_chunks"),
        ("chroma", "plain_chunks_docx"), ("chroma", "chunks_with_path_docx"), ("qdrant", "enriched_chunks_docx")]


def test_qdrant_uses_the_plain_and_the_summary_vectors_of_its_own_source():
    (_, _, source, folders), = runner.plan(["qdrant"], ["pdf/docling"])
    assert source == "pdf/docling"
    assert [f.as_posix().split("output/embeddings/")[-1] for f in folders] == ["plain_chunk/docling", "summary_questions/docling"]


def test_all_loads_every_collection(monkeypatch):
    done = []
    monkeypatch.setattr(runner, "load_one", lambda store, name, source, folders: done.append(name))
    assert runner.main([]) == 0
    assert len(done) == 12 and "enriched_chunks" in done and "plain_chunks_pymupdf" in done


def test_one_store_and_one_source(monkeypatch):
    done = []
    monkeypatch.setattr(runner, "load_one", lambda store, name, source, folders: done.append((store, name, source)))
    assert runner.main(["--store", "qdrant", "--source", "docx"]) == 0
    assert done == [("qdrant", "enriched_chunks_docx", "docx")]


# ---- errors ------------------------------------------------------------------


def test_a_missing_vector_file_names_the_file_and_the_fix(tmp_path):
    (tmp_path / "vectors.npy").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match=r"ids.json is missing; run python -m src.embedding.runner first"):
        runner.check_vectors(tmp_path)


def test_a_failing_load_does_not_stop_the_others_and_gives_exit_1(monkeypatch, capsys):
    done = []

    def load(store, name, source, folders):
        if name == "plain_chunks_docx":
            raise ConnectionError("could not reach localhost:8000")
        if name == "enriched_chunks_docx":
            raise SystemExit("ids.json and vectors.npy do not have the same length. Stopping.")
        done.append(name)

    monkeypatch.setattr(runner, "load_one", load)
    assert runner.main(["--source", "docx"]) == 1
    assert done == ["chunks_with_path_docx"]
    err = capsys.readouterr().err
    assert "error: plain_chunks_docx: ConnectionError: could not reach localhost:8000" in err
    assert "error: enriched_chunks_docx: ids.json and vectors.npy do not have the same length" in err


def test_a_missing_folder_is_reported_before_any_server_is_called(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(runner, "vector_folder", lambda variant, source: tmp_path / variant)
    assert runner.main(["--store", "chroma", "--source", "md"]) == 1
    assert "vectors.npy is missing" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--store", "faiss"], ["--source", "html"]])
def test_a_wrong_argument_stops_with_usage(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        runner.main(argv)
    assert stop.value.code == 2 and "usage:" in capsys.readouterr().err


# ---- which load function each store uses ---------------------------------------


def write_vector_files(*folders):
    """Empty stand-ins for the two files check_vectors looks for."""
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "vectors.npy").write_bytes(b"")
        (folder / "ids.json").write_text("[]", encoding="utf-8")


def test_a_chroma_load_goes_to_load_variant_with_its_folder_and_source(monkeypatch, tmp_path):
    from src.indexing import load_chroma
    calls = []
    monkeypatch.setattr(load_chroma, "load_variant", lambda folder, name, source: calls.append((folder, name, source)))
    write_vector_files(tmp_path / "plain")
    runner.load_one("chroma", "plain_chunks_docx", "docx", [tmp_path / "plain"])
    assert calls == [(tmp_path / "plain", "plain_chunks_docx", "docx")]


def test_a_qdrant_load_goes_to_load_enriched_with_both_folders(monkeypatch, tmp_path):
    from src.indexing import load_qdrant
    calls = []
    monkeypatch.setattr(load_qdrant, "load_enriched",
                        lambda text, summary, collection, source: calls.append((text, summary, collection, source)))
    write_vector_files(tmp_path / "text", tmp_path / "summary")
    runner.load_one("qdrant", "enriched_chunks", "md", [tmp_path / "text", tmp_path / "summary"])
    assert calls == [(tmp_path / "text", tmp_path / "summary", "enriched_chunks", "md")]


def test_load_one_checks_the_files_before_calling_a_store(monkeypatch, tmp_path):
    from src.indexing import load_qdrant
    called = []
    monkeypatch.setattr(load_qdrant, "load_enriched", lambda *args, **kwargs: called.append(True))
    write_vector_files(tmp_path / "text")
    with pytest.raises(FileNotFoundError, match="summary"):
        runner.load_one("qdrant", "enriched_chunks", "md", [tmp_path / "text", tmp_path / "summary"])
    assert called == []
