"""Tests for src/embedding/runner.py and the folder helpers in embed_chunks.py.

The model is never loaded: embed_variant and load_model are swapped for small stand-ins, and the
vector folders point into a temporary folder.
"""

import pytest

from src.embedding import embed_chunks, runner


def use_tmp_folders(monkeypatch, tmp_path):
    """Point every vector folder at tmp_path/<variant>/<source>, and record the embed calls."""
    monkeypatch.setattr(runner, "vector_folder", lambda variant, source: tmp_path / variant / source.split("/")[-1])
    monkeypatch.setattr(runner, "load_model", lambda: "model")
    calls = []

    def fake_embed(variant, folder, limit=None, source=None, model=None):
        calls.append((variant, source, limit, str(folder)))

    monkeypatch.setattr(runner, "embed_variant", fake_embed)
    return calls


def make_done(tmp_path, variant, source):
    folder = tmp_path / variant / source
    folder.mkdir(parents=True)
    (folder / "vectors.npy").write_bytes(b"x")


# ============================================================================
# GROUP 1: one folder layout for every source
# ============================================================================


@pytest.mark.parametrize("variant, source, ending", [
    ("plain", "md", "plain_chunk/md"),
    ("with_path", "docx", "plain_chunk_with_path/docx"),
    ("summary_questions", "pdf/pymupdf", "summary_questions/pymupdf"),
    ("plain", "pdf/docling", "plain_chunk/docling"),
])
def test_every_source_has_the_same_folder_layout(variant, source, ending):
    folder = embed_chunks.vector_folder(variant, source)
    assert folder.as_posix().endswith("output/embeddings/" + ending)


def test_an_unknown_variant_or_source_is_named_in_the_error():
    with pytest.raises(ValueError, match="unknown variant 'enriched'"):
        embed_chunks.vector_folder("enriched", "md")
    with pytest.raises(ValueError, match="unknown source 'pdf'"):
        embed_chunks.vector_folder("plain", "pdf")


def test_embed_variant_with_no_chunks_says_so(monkeypatch):
    monkeypatch.setattr(embed_chunks, "read_chunks", lambda limit, source: [])
    with pytest.raises(ValueError, match="no enriched chunks found for source 'docx'"):
        embed_chunks.embed_variant("plain", "unused", source="docx", model="model")


# ============================================================================
# GROUP 2: the runner
# ============================================================================


def test_all_runs_every_source_and_variant_with_one_model_load(monkeypatch, tmp_path):
    calls = use_tmp_folders(monkeypatch, tmp_path)
    loads = []
    monkeypatch.setattr(runner, "load_model", lambda: loads.append(1) or "model")
    assert runner.main([]) == 0
    assert len(calls) == 12 and len(loads) == 1
    assert {(variant, source) for variant, source, _, _ in calls} == {
        (v, s) for v in ("plain", "with_path", "summary_questions") for s in ("md", "docx", "pdf/pymupdf", "pdf/docling")}


def test_one_source_and_one_variant(monkeypatch, tmp_path):
    calls = use_tmp_folders(monkeypatch, tmp_path)
    assert runner.main(["--source", "pdf/docling", "--variant", "with_path"]) == 0
    assert calls == [("with_path", "pdf/docling", None, str(tmp_path / "with_path" / "docling"))]


def test_finished_folders_are_skipped(monkeypatch, tmp_path, capsys):
    calls = use_tmp_folders(monkeypatch, tmp_path)
    make_done(tmp_path, "plain", "md")
    assert runner.main(["--source", "md"]) == 0
    assert [(v, s) for v, s, _, _ in calls] == [("with_path", "md"), ("summary_questions", "md")]
    assert "skip plain / md" in capsys.readouterr().out


def test_nothing_to_do_does_not_load_the_model(monkeypatch, tmp_path, capsys):
    use_tmp_folders(monkeypatch, tmp_path)
    make_done(tmp_path, "plain", "docx")
    monkeypatch.setattr(runner, "load_model", lambda: pytest.fail("the model must not be loaded"))
    assert runner.main(["--source", "docx", "--variant", "plain"]) == 0
    assert "nothing to embed" in capsys.readouterr().out


def test_force_embeds_a_finished_folder_again(monkeypatch, tmp_path):
    calls = use_tmp_folders(monkeypatch, tmp_path)
    make_done(tmp_path, "plain", "md")
    assert runner.main(["--source", "md", "--variant", "plain", "--force"]) == 0
    assert len(calls) == 1


def test_a_quick_try_never_writes_to_the_real_folder(monkeypatch, tmp_path):
    calls = use_tmp_folders(monkeypatch, tmp_path)
    make_done(tmp_path, "plain", "md")
    assert runner.main(["--source", "md", "--variant", "plain", "--limit", "5"]) == 0
    (_, _, limit, folder), = calls
    assert limit == 5 and "embedding_try_" in folder and str(tmp_path) not in folder


# ============================================================================
# GROUP 3: errors
# ============================================================================


def test_a_failing_run_does_not_stop_the_others_and_gives_exit_1(monkeypatch, tmp_path, capsys):
    calls = use_tmp_folders(monkeypatch, tmp_path)

    def embed(variant, folder, limit=None, source=None, model=None):
        if source == "docx":
            raise ValueError("no enriched chunks found for source 'docx'")
        if source == "pdf/pymupdf":
            raise SystemExit("A text is longer than the model limit, so it would be cut off. Stopping.")
        calls.append(source)

    monkeypatch.setattr(runner, "embed_variant", embed)
    assert runner.main(["--variant", "plain"]) == 1
    assert calls == ["md", "pdf/docling"]
    err = capsys.readouterr().err
    assert "error: plain / docx: no enriched chunks found" in err
    assert "error: plain / pdf/pymupdf: A text is longer than the model limit" in err


@pytest.mark.parametrize("argv", [["--source", "pdf"], ["--variant", "enriched"], ["--limit", "x"]])
def test_a_wrong_argument_stops_with_usage(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        runner.main(argv)
    assert stop.value.code == 2 and "usage:" in capsys.readouterr().err
