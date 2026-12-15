"""Tests for the steps shared by the parsing runners (src/parsing/common.py)
and for the entry point that picks a source (src/parsing/runner.py)."""

import json

import pytest

from src.parsing import common, runner

CONTENT = {"blocks": [{"type": "paragraph", "text": "hello"}], "sections": []}


def make_registry(tmp_path, fmt="pdf", names=("a",)):
    """A registry with one company 'Acme' that lists the given documents."""
    registry = tmp_path / "registry"
    file = registry / "Acme" / fmt / "registry.jsonl"
    file.parent.mkdir(parents=True)
    records = [{"doc_id": f"id-{n}", "doc_key": [n], "path": f"Acme/{fmt}/{n}.{fmt}"} for n in names]
    file.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return registry


# ---- saving ----------------------------------------------------------------


def test_a_document_without_a_parser_is_saved_under_its_format(tmp_path):
    document = {"company": "Acme", "format": "docx", "doc_key": ["guide"], "content": CONTENT}
    out = common.save_document(tmp_path, document)
    assert out == tmp_path / "Acme" / "docx" / "guide.json"
    assert json.loads(out.read_text(encoding="utf-8")) == document


def test_a_document_with_a_parser_gets_a_parser_folder(tmp_path):
    document = {"company": "Acme", "format": "pdf", "doc_key": ["guide"], "parser": "docling", "content": CONTENT}
    out = common.save_document(tmp_path, document)
    assert out == tmp_path / "Acme" / "pdf" / "docling" / "guide.json"


def test_saving_leaves_no_temporary_file(tmp_path):
    document = {"company": "Acme", "format": "md", "doc_key": ["guide"], "content": CONTENT}
    common.save_document(tmp_path, document)
    assert list(tmp_path.rglob("*.tmp")) == []


# ---- the shared loop -------------------------------------------------------


def test_run_source_saves_each_document_with_its_parser_name(tmp_path):
    registry = make_registry(tmp_path)
    saved, problems = common.run_source(tmp_path, registry, tmp_path / "out", "pdf", lambda p: (CONTENT, []), "pymupdf")
    assert [path.name for path, _ in saved] == ["a.json"]
    assert problems == []
    document = json.loads(saved[0][0].read_text(encoding="utf-8"))
    assert list(document) == ["doc_id", "doc_key", "path", "company", "format", "parser", "content"]


def test_run_source_reports_a_file_that_fails_and_continues(tmp_path):
    registry = make_registry(tmp_path, names=("bad", "good"))

    def parse(path):
        if path.name == "bad.pdf":
            raise ValueError("broken file")
        return CONTENT, []

    saved, problems = common.run_source(tmp_path, registry, tmp_path / "out", "pdf", parse)
    assert [path.name for path, _ in saved] == ["good.json"]
    assert problems == ["Acme/pdf/bad.pdf: broken file"]


def test_run_source_reports_a_file_with_no_content(tmp_path):
    registry = make_registry(tmp_path)
    empty = {"blocks": [], "sections": []}
    saved, problems = common.run_source(tmp_path, registry, tmp_path / "out", "pdf", lambda p: (empty, []))
    assert saved == []
    assert "no content found" in problems[0]


def test_run_source_reports_outline_entries_that_were_not_found(tmp_path):
    registry = make_registry(tmp_path)
    saved, problems = common.run_source(tmp_path, registry, tmp_path / "out", "pdf", lambda p: (CONTENT, ["Intro"]))
    assert len(saved) == 1  # the document is still saved
    assert "outline entries not found" in problems[0]


def test_run_source_raises_when_the_registry_folder_is_missing(tmp_path):
    with pytest.raises(NotADirectoryError):
        common.run_source(tmp_path, tmp_path / "nope", tmp_path / "out", "pdf", lambda p: (CONTENT, []))


# ---- the printed summary and exit code -------------------------------------


def settings(tmp_path):
    """A config that points the three parsing folders into the temporary folder."""
    return {"paths": {"dataset_dir": str(tmp_path), "registry_dir": str(tmp_path / "registry"), "parsed_dir": str(tmp_path / "out")}}


def test_a_missing_registry_is_a_clear_error_and_exit_code_1(tmp_path, capsys):
    code = common.run_and_print(lambda d, r, p: common.run_source(d, r, p, "pdf", lambda x: (CONTENT, [])), settings(tmp_path))
    assert code == 1
    assert "registry folder not found" in capsys.readouterr().err


def test_a_summary_is_printed_on_success(tmp_path, capsys):
    make_registry(tmp_path)
    code = common.run_and_print(lambda d, r, p: common.run_source(d, r, p, "pdf", lambda x: (CONTENT, [])), settings(tmp_path))
    assert code == 0
    assert "parsed 1, problems 0" in capsys.readouterr().out


# ---- the entry point -------------------------------------------------------


class FakeRunner:
    """Stands in for a source's runner module and records that it ran."""

    def __init__(self, code=0):
        self.code, self.ran = code, False

    def main(self):
        self.ran = True
        return self.code


def fake_sources(monkeypatch, codes):
    """Replace the four real runners with fakes that return these exit codes. Returns the fakes."""
    fakes = {name: FakeRunner(code) for name, code in codes.items()}
    monkeypatch.setattr(runner, "SOURCES", {name: name for name in fakes})
    monkeypatch.setattr(runner.importlib, "import_module", lambda name: fakes[name])
    return fakes


def test_the_entry_point_runs_every_source_by_default(monkeypatch):
    fakes = fake_sources(monkeypatch, {"md": 0, "docx": 0})
    assert runner.main([]) == 0
    assert all(f.ran for f in fakes.values())


def test_the_entry_point_runs_only_the_chosen_source(monkeypatch):
    fakes = fake_sources(monkeypatch, {"md": 0, "docx": 0})
    assert runner.main(["--source", "docx"]) == 0
    assert fakes["docx"].ran and not fakes["md"].ran


def test_a_failing_source_does_not_stop_the_others_but_sets_exit_code_1(monkeypatch):
    fakes = fake_sources(monkeypatch, {"md": 1, "docx": 0})
    assert runner.main([]) == 1
    assert fakes["docx"].ran


def test_an_unknown_source_is_refused(monkeypatch):
    fake_sources(monkeypatch, {"md": 0})
    with pytest.raises(SystemExit):
        runner.main(["--source", "html"])
