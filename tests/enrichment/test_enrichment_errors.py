"""Negative tests for the enrichment layer: bad settings, broken input files and odd model replies.

Each test checks two things: the code does not crash with a raw Python error, and the message
names the file, the chunk and what is wrong, so the fix is clear. For run_full.py a broken input
stops the job before the model is loaded, so it costs seconds, not a GPU job.
"""

import json

import pytest

from src.enrichment import fix_unreadable_replies as fix
from src.enrichment import run_full

SUMMARY = run_full.load_script("summary")
KEYWORDS = run_full.load_script("keywords")
RELATED = run_full.load_script("related")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def good_chunk(**changes):
    chunk = {"id": "x", "text": "The boot holds 400 litres.", "path": "Guide > Cargo"}
    chunk.update(changes)
    return chunk


def no_model():
    raise AssertionError("the model must not be loaded")


# ============================================================================
# GROUP 1: run_full.py settings
# ============================================================================


def test_an_empty_model_path_is_reported_not_read_as_the_current_folder(monkeypatch):
    monkeypatch.setattr(run_full, "MODEL_PATH", run_full.home(""))
    with pytest.raises(SystemExit, match="MODEL_PATH is not set"):
        run_full.main()


def test_a_model_path_that_is_a_file_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(run_full, "MODEL_PATH", write(tmp_path / "model.txt", "not a folder"))
    with pytest.raises(SystemExit, match="model folder not found"):
        run_full.main()


# ============================================================================
# GROUP 2: run_full.py broken chunk files (checked before the model is loaded)
# ============================================================================


@pytest.mark.parametrize("content, message", [
    ("[{", "Acme/docx/guide.json: not valid JSON"),
    ('{"id": "x"}', "Acme/docx/guide.json: expected a list of chunks, found dict"),
    ('["just text"]', "Acme/docx/guide.json, chunk 1: expected an object, found str"),
    (json.dumps([good_chunk(), good_chunk(text=None)]), "Acme/docx/guide.json, chunk 2: the 'text' field is missing or not text"),
    (json.dumps([{"id": "x", "text": "t"}]), "Acme/docx/guide.json, chunk 1: the 'path' field is missing or not text"),
    (json.dumps([good_chunk(id=7)]), "Acme/docx/guide.json, chunk 1: the 'id' field is missing or not text"),
])
def test_a_broken_chunk_file_is_named_with_what_is_wrong(tmp_path, content, message):
    file = write(tmp_path / "Acme" / "docx" / "guide.json", content)
    with pytest.raises(SystemExit) as stop:
        run_full.read_chunk_file(file, tmp_path)
    assert str(stop.value).startswith(message)


def test_a_chunk_file_that_is_not_utf8_is_reported(tmp_path):
    file = tmp_path / "Acme" / "md" / "guide.json"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"\xff\xfe\x00broken")
    with pytest.raises(SystemExit, match="Acme/md/guide.json: not UTF-8 text"):
        run_full.read_chunk_file(file, tmp_path)


def test_an_empty_chunk_file_is_fine(tmp_path):
    file = write(tmp_path / "Acme" / "md" / "guide.json", "[]")
    assert run_full.read_chunk_file(file, tmp_path) == []


def test_enrich_stops_on_a_broken_file_before_loading_the_model(monkeypatch, tmp_path):
    monkeypatch.setattr(run_full, "CHUNKS_DIR", tmp_path / "chunks")
    monkeypatch.setattr(run_full, "DOCS_DIR", tmp_path / "document")
    monkeypatch.setattr(run_full, "OUT_DIR", tmp_path / "results")
    monkeypatch.setattr(run_full, "MODEL_PATH", tmp_path / "Qwen2.5-32B-Instruct")
    monkeypatch.setattr(run_full, "load_model", no_model)
    write(tmp_path / "chunks" / "Acme" / "docx" / "guide.json", "[{")
    with pytest.raises(SystemExit, match="Acme/docx/guide.json: not valid JSON"):
        run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    assert not (tmp_path / "results").exists()                         # nothing written, no marker either


def test_repair_stops_on_a_broken_result_file_before_loading_the_model(monkeypatch, tmp_path):
    monkeypatch.setattr(run_full, "OUT_DIR", tmp_path / "results")
    monkeypatch.setattr(run_full, "DOCS_DIR", tmp_path / "document")
    monkeypatch.setattr(run_full, "MODEL_PATH", tmp_path / "Qwen2.5-32B-Instruct")
    monkeypatch.setattr(run_full, "load_model", no_model)
    write(tmp_path / "results" / "Acme" / "md" / "guide.json", json.dumps([{"id": "x", "text": "t"}]))
    with pytest.raises(SystemExit, match="Acme/md/guide.json, chunk 1: the 'path' field"):
        run_full.repair(SUMMARY)


# ============================================================================
# GROUP 3: odd model replies never crash the reply readers
# ============================================================================


@pytest.mark.parametrize("reply", [None, 42, ["a list"], "", "}{", "{", "null", '{"summary": null, "questions": null}'])
def test_the_reply_readers_never_crash(reply):
    assert "error" in SUMMARY.read_reply(reply)
    assert KEYWORDS.read_reply(reply) is None
    assert RELATED.read_reply(reply) is None


@pytest.mark.parametrize("reply", [None, "", "{", '{"summary": "S."}'])
def test_diagnose_always_gives_a_reason(reply):
    reason = run_full.diagnose(reply or "", "stop")
    assert isinstance(reason, str) and reason


def test_a_keyword_with_regex_characters_is_matched_literally():
    # "(", "*" and "+" must not break the pattern or match something else.
    kept, dropped = KEYWORDS.check_keywords(["price (EUR)", "a*b", "x+"], good_chunk(text="The price (EUR) is 5."))
    assert kept == ["price (EUR)"] and dropped == ["a*b", "x+"]


# ============================================================================
# GROUP 4: fix_unreadable_replies.py
# ============================================================================


def test_fix_main_with_a_missing_results_folder_returns_1(tmp_path, capsys):
    assert fix.main([str(tmp_path / "nowhere"), str(tmp_path / "fixed")]) == 1
    assert "error: results folder not found" in capsys.readouterr().err


def test_fix_main_refuses_to_write_over_the_original(tmp_path, capsys):
    (tmp_path / "results").mkdir()
    assert fix.main([str(tmp_path / "results"), str(tmp_path / "results")]) == 1
    assert "must go to a different folder" in capsys.readouterr().err


@pytest.mark.parametrize("content, message", [
    ("[{", "Acme/md/guide.json: not valid JSON"),
    ('{"a": 1}', "Acme/md/guide.json: expected a list of enriched chunks"),
    ('[{"failures": {"related words": {"raw_reply": "x"}}}]', "Acme/md/guide.json, chunk 1: has failures but no 'enrichment' block"),
])
def test_fix_main_names_a_broken_file_and_writes_nothing(tmp_path, capsys, content, message):
    write(tmp_path / "results" / "Acme" / "docx" / "fine.json", "[]")
    write(tmp_path / "results" / "Acme" / "md" / "guide.json", content)
    assert fix.main([str(tmp_path / "results"), str(tmp_path / "fixed")]) == 1
    assert f"error: {message}" in capsys.readouterr().err
    assert not (tmp_path / "fixed").exists()                           # the good file was not written either


def test_a_failure_without_a_raw_reply_is_left_alone():
    record = {"enrichment": {}, "missing": ["related words: bad reply"],
              "failures": {"related words": {"reason": "invalid JSON"}}}
    assert fix.fix_record(record) == []
    assert record["failures"] == {"related words": {"reason": "invalid JSON"}}


def test_a_fix_works_even_if_missing_does_not_name_the_failure():
    # An older record may lack the "missing" entry; the fix must not crash on it.
    record = {"text": "The boot.", "path": "Guide", "enrichment": {},
              "failures": {"related words": {"reason": "r", "raw_reply": '{"related_words": ["trunk"]}'}}}
    assert fix.fix_record(record) == ["related words"]
    assert record["missing"] == [] and record["enrichment"]["related_words"] == ["trunk"]


def test_an_unknown_failure_kind_is_left_alone():
    record = {"enrichment": {}, "missing": ["keywords: bad reply"],
              "failures": {"keywords": {"reason": "r", "raw_reply": "no json"}}}
    assert fix.fix_record(record) == [] and "keywords" in record["failures"]


# ============================================================================
# GROUP 5: files that cannot be written
# ============================================================================


def test_a_results_folder_that_cannot_be_made_stops_before_the_model(monkeypatch, tmp_path):
    monkeypatch.setattr(run_full, "CHUNKS_DIR", tmp_path / "chunks")
    monkeypatch.setattr(run_full, "DOCS_DIR", tmp_path / "document")
    monkeypatch.setattr(run_full, "OUT_DIR", write(tmp_path / "results", "a file, not a folder"))
    monkeypatch.setattr(run_full, "MODEL_PATH", tmp_path / "Qwen2.5-32B-Instruct")
    monkeypatch.setattr(run_full, "REPAIR", False)
    monkeypatch.setattr(run_full, "load_model", no_model)
    (tmp_path / "Qwen2.5-32B-Instruct").mkdir()
    write(tmp_path / "chunks" / "Acme" / "docx" / "guide.json", json.dumps([good_chunk()]))
    with pytest.raises(SystemExit, match="cannot read or write the files: .*results"):
        run_full.main()


@pytest.mark.parametrize("error", [PermissionError("Permission denied: 'results/run_log.jsonl'"),
                                   OSError(28, "No space left on device")])
def test_a_write_error_during_the_run_is_a_clear_message(monkeypatch, tmp_path, error):
    monkeypatch.setattr(run_full, "MODEL_PATH", tmp_path)
    monkeypatch.setattr(run_full, "REPAIR", True)

    def fail(*modules):
        raise error

    monkeypatch.setattr(run_full, "repair", fail)
    with pytest.raises(SystemExit, match="cannot read or write the files: "):
        run_full.main()
