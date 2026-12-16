"""Tests for src/enrichment/run_full.py: finding the chunk files of every source, the
whole-document text each one gets, the small helpers, and whole runs in both modes.

Each test writes a few small files in a temporary folder and points the script's folders there,
so the tests never touch the real data and never load vLLM. The last group runs enrich() and
repair() from start to end with a fake model that gives fixed replies.
"""

import json
import sys
from types import SimpleNamespace

import pytest

from src.enrichment import run_full


# ---- helpers used by the tests ---------------------------------------------


def clean(name):
    """A stand-in for the tested script's clean(): lower case is enough here."""
    return name.lower()


def chunk(text, path="Guide > Setup"):
    return {"id": "x", "text": text, "path": path}


def write_chunks(chunks_dir, relative, chunks):
    file = chunks_dir / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(chunks), encoding="utf-8")


def set_folders(monkeypatch, tmp_path):
    """Point the script at folders inside tmp_path. Returns (chunks, documents, results)."""
    folders = tmp_path / "chunks", tmp_path / "document", tmp_path / "results"
    monkeypatch.setattr(run_full, "CHUNKS_DIR", folders[0])
    monkeypatch.setattr(run_full, "DOCS_DIR", folders[1])
    monkeypatch.setattr(run_full, "OUT_DIR", folders[2])
    return folders


# ============================================================================
# GROUP 1: the whole-document text
# ============================================================================


def test_the_document_of_a_non_markdown_source_is_its_chunks_in_order():
    chunks = [chunk("First part.", "Guide > Setup"), chunk("Second part.", "Guide > Setup"), chunk("Third.", "Guide > Use")]
    text = run_full.document_from_chunks(chunks)
    assert text == "## Guide > Setup\nFirst part.\nSecond part.\n\n## Guide > Use\nThird."


def test_a_markdown_chunk_file_gets_the_original_markdown_file(monkeypatch, tmp_path):
    _, documents, _ = set_folders(monkeypatch, tmp_path)
    (documents / "Acme" / "md").mkdir(parents=True)
    (documents / "Acme" / "md" / "Guide.md").write_text("# Guide\nThe original.", encoding="utf-8")
    markdown_files = run_full.markdown_documents(clean)
    relative = run_full.Path("Acme/md/guide.json")
    assert run_full.document_text(relative, [chunk("ignored")], markdown_files, clean) == "# Guide\nThe original."


def test_a_pdf_chunk_file_gets_its_own_chunks_not_the_markdown(monkeypatch, tmp_path):
    _, documents, _ = set_folders(monkeypatch, tmp_path)
    (documents / "Acme" / "md").mkdir(parents=True)
    (documents / "Acme" / "md" / "Guide.md").write_text("# Guide\nThe original.", encoding="utf-8")
    markdown_files = run_full.markdown_documents(clean)
    relative = run_full.Path("Acme/pdf/docling/guide.json")
    text = run_full.document_text(relative, [chunk("As Docling read it.")], markdown_files, clean)
    assert "As Docling read it." in text and "The original." not in text


def test_a_markdown_chunk_file_without_its_document_gets_none(monkeypatch, tmp_path):
    set_folders(monkeypatch, tmp_path)
    relative = run_full.Path("Acme/md/guide.json")
    assert run_full.document_text(relative, [chunk("x")], {}, clean) is None


# ============================================================================
# GROUP 2: finding the files to do
# ============================================================================


def test_every_source_is_found_and_done_files_are_skipped(monkeypatch, tmp_path):
    chunks_dir, documents, results = set_folders(monkeypatch, tmp_path)
    (documents / "Acme" / "md").mkdir(parents=True)
    (documents / "Acme" / "md" / "Guide.md").write_text("# Guide", encoding="utf-8")
    for source in ("md", "docx", "pdf/pymupdf", "pdf/docling"):
        write_chunks(chunks_dir, f"Acme/{source}/guide.json", [chunk("Some text.")])
    # The md file is done already: it has a result file.
    write_chunks(results, "Acme/md/guide.json", [chunk("Some text.")])

    all_files, pending, no_document = run_full.find_pending(clean)
    assert len(all_files) == 4
    assert sorted(f.relative_to(chunks_dir).as_posix() for f, _ in pending) == [
        "Acme/docx/guide.json", "Acme/pdf/docling/guide.json", "Acme/pdf/pymupdf/guide.json"]
    assert no_document == []


def test_only_the_chosen_sources_are_found(monkeypatch, tmp_path):
    chunks_dir, _, _ = set_folders(monkeypatch, tmp_path)
    monkeypatch.setattr(run_full, "SOURCES", ["docx"])
    write_chunks(chunks_dir, "Acme/docx/guide.json", [chunk("Some text.")])
    write_chunks(chunks_dir, "Acme/pdf/docling/guide.json", [chunk("Some text.")])
    assert [f.relative_to(chunks_dir).as_posix() for f in run_full.find_chunk_files(chunks_dir)] == ["Acme/docx/guide.json"]


def test_a_markdown_chunk_file_with_no_document_is_reported(monkeypatch, tmp_path):
    chunks_dir, _, _ = set_folders(monkeypatch, tmp_path)
    write_chunks(chunks_dir, "Acme/md/lost.json", [chunk("Some text.")])
    _, pending, no_document = run_full.find_pending(clean)
    assert pending == [] and [f.name for f in no_document] == ["lost.json"]


# ============================================================================
# GROUP 3: small helpers
# ============================================================================


def test_home_expands_the_tilde():
    assert run_full.home("~/data") == run_full.Path.home() / "data"


def test_save_json_writes_the_file_and_leaves_no_temporary_file(tmp_path):
    target = tmp_path / "a" / "b.json"
    run_full.save_json(target, [{"text": "é"}])
    assert json.loads(target.read_text(encoding="utf-8")) == [{"text": "é"}]
    assert [p.name for p in target.parent.iterdir()] == ["b.json"]


@pytest.mark.parametrize("reply, finish, reason", [
    ('{"summary": "S."', "length", "the reply was cut off at the token limit"),
    ("I cannot help.", "stop", "no JSON object in the reply"),
    ('{"summary": S.}', "stop", "invalid JSON: Expecting value (at character 12)"),
    ('{"summary": "S."}', "stop", "the JSON has no summary key or no questions key"),
    ('{"summary": 1, "questions": []}', "stop", "summary is not text or questions is not a list"),
])
def test_diagnose_says_why_a_reply_failed(reply, finish, reason):
    assert run_full.diagnose(reply, finish) == reason


def test_load_script_stops_when_the_script_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(run_full, "SCRIPTS_DIR", tmp_path)
    with pytest.raises(SystemExit, match="cannot find"):
        run_full.load_script("keywords")


def test_one_results_folder_never_mixes_two_models(monkeypatch, tmp_path):
    _, _, results = set_folders(monkeypatch, tmp_path)
    monkeypatch.setattr(run_full, "MODEL_PATH", tmp_path / "Qwen2.5-32B-Instruct")
    results.mkdir()
    (results / "MODEL.txt").write_text("Qwen3-32B\n")
    with pytest.raises(SystemExit, match="already holds results of Qwen3-32B"):
        run_full.check_model_marker()
    (results / "MODEL.txt").write_text("Qwen2.5-32B-Instruct\n")
    assert run_full.check_model_marker() == results / "MODEL.txt"


def test_main_stops_when_the_model_folder_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(run_full, "MODEL_PATH", tmp_path / "no-model")
    with pytest.raises(SystemExit, match="model folder not found"):
        run_full.main()


@pytest.mark.parametrize("repair_mode, expected", [(False, "enrich"), (True, "repair")])
def test_main_picks_the_mode(monkeypatch, tmp_path, repair_mode, expected):
    monkeypatch.setattr(run_full, "MODEL_PATH", tmp_path)
    monkeypatch.setattr(run_full, "REPAIR", repair_mode)
    called = []
    monkeypatch.setattr(run_full, "enrich", lambda *modules: called.append("enrich"))
    monkeypatch.setattr(run_full, "repair", lambda *modules: called.append("repair"))
    run_full.main()
    assert called == [expected]


# ============================================================================
# GROUP 4: a whole run with a fake model instead of vLLM
# ============================================================================

SUMMARY = run_full.load_script("summary")
KEYWORDS = run_full.load_script("keywords")
RELATED = run_full.load_script("related")

GOOD_REPLIES = {
    SUMMARY.SYSTEM: '{"summary": "Boot space.", "questions": ["How big is the boot?"]}',
    KEYWORDS.SYSTEM: '{"keywords": ["boot", "trunk"]}',             # "trunk" is not in the chunk
    RELATED.SYSTEM: '{"related_words": ["trunk", "boot"]}',         # "boot" is in the chunk
}


class FakeModel:
    """Stands in for vLLM's LLM. `replies` maps a system prompt to the reply text, or to a list
    of replies to give one after another (one per call to chat)."""

    def __init__(self, replies):
        self.replies = dict(replies)
        self.calls = []                                   # (conversations, settings) of every call

    def get_tokenizer(self):
        return SimpleNamespace(encode=lambda text: text.split())

    def chat(self, conversations, params, use_tqdm=False, chat_template_kwargs=None):
        self.calls.append((conversations, params))
        outputs = []
        for conversation in conversations:
            reply = self.replies[conversation[0]["content"]]
            if isinstance(reply, list):
                reply = reply[min(len(self.calls), len(reply)) - 1]
            texts = reply if isinstance(reply, tuple) else (reply,) * params.get("n", 1)
            outputs.append(SimpleNamespace(
                prompt_token_ids=[1, 2, 3],
                outputs=[SimpleNamespace(text=t, token_ids=[1], finish_reason="stop") for t in texts]))
        return outputs


def use_fake_model(monkeypatch, tmp_path, replies):
    """Point the script at tmp_path and at a fake model. Returns the fake model."""
    folders = set_folders(monkeypatch, tmp_path)
    monkeypatch.setattr(run_full, "MODEL_PATH", tmp_path / "Qwen2.5-32B-Instruct")
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **settings: settings))
    model = FakeModel(replies)
    monkeypatch.setattr(run_full, "load_model", lambda: (model, 1.0, "fake"))
    (folders[1] / "Acme" / "md").mkdir(parents=True)
    (folders[1] / "Acme" / "md" / "Guide.md").write_text("# Guide\nThe boot holds 400 litres.", encoding="utf-8")
    write_chunks(folders[0], "Acme/md/guide.json", [chunk("The boot holds 400 litres.")])
    write_chunks(folders[0], "Acme/docx/guide.json", [chunk("The boot holds 400 litres."), chunk("Thank you.", "Guide > End")])
    return model


def no_model():
    raise AssertionError("the model must not be loaded")


def test_enrich_saves_every_document_with_the_checks_applied(monkeypatch, tmp_path):
    use_fake_model(monkeypatch, tmp_path, GOOD_REPLIES)
    monkeypatch.setattr(run_full, "GROUP_DOCS", 1)                  # one document per group: two groups
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)

    results = tmp_path / "results"
    record = json.loads((results / "Acme" / "md" / "guide.json").read_text(encoding="utf-8"))[0]
    assert record["text"] == "The boot holds 400 litres." and record["missing"] == []
    assert record["enrichment"] == {
        "summary": "Boot space.", "questions": ["How big is the boot?"],
        "keywords": ["boot"], "dropped_keywords": ["trunk"],
        "related_words": ["trunk"], "dropped_related_words": ["boot"]}
    assert len(json.loads((results / "Acme" / "docx" / "guide.json").read_text(encoding="utf-8"))) == 2
    assert (results / "MODEL.txt").read_text() == "Qwen2.5-32B-Instruct\n"
    log = json.loads((results / "run_log.jsonl").read_text().splitlines()[-1])
    assert log["mode"] == "enrich" and log["documents"] == 2 and log["chunks"] == 3 and log["bad_replies"] == 0


def test_enrich_gives_the_summary_prompt_the_right_document(monkeypatch, tmp_path):
    model = use_fake_model(monkeypatch, tmp_path, GOOD_REPLIES)
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    summary_messages = [c[1]["content"] for c in model.calls[0][0] if c[0]["content"] == SUMMARY.SYSTEM]
    assert any(m.startswith("Whole document:\n# Guide\nThe boot holds 400 litres.") for m in summary_messages)   # md: the file
    assert any(m.startswith("Whole document:\n## Guide > Setup") for m in summary_messages)                     # docx: its chunks
    assert model.calls[0][1] == {"temperature": 0.0, "max_tokens": 1024}


def test_a_second_run_skips_done_documents_and_does_not_load_the_model(monkeypatch, tmp_path, capsys):
    use_fake_model(monkeypatch, tmp_path, GOOD_REPLIES)
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    monkeypatch.setattr(run_full, "load_model", no_model)
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    assert "Nothing left to do. Not loading the model." in capsys.readouterr().out


def test_bad_replies_are_kept_with_their_reason(monkeypatch, tmp_path):
    replies = {SUMMARY.SYSTEM: '{"summary": "S."', KEYWORDS.SYSTEM: "no json", RELATED.SYSTEM: '{"related_words": []}'}
    use_fake_model(monkeypatch, tmp_path, replies)
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    record = json.loads((tmp_path / "results" / "Acme" / "md" / "guide.json").read_text(encoding="utf-8"))[0]
    assert record["missing"] == [run_full.SUMMARY_FAILED, "keywords: bad reply"]
    assert record["failures"]["summary and questions"] == {"reason": "no JSON object in the reply",
                                                            "raw_reply": '{"summary": "S."'}
    assert record["failures"]["keywords"]["raw_reply"] == "no json"
    assert record["enrichment"]["summary"] is None and record["enrichment"]["keywords"] is None
    assert record["enrichment"]["related_words"] == []                 # an empty list is an answer, not a failure


def test_a_too_long_document_is_left_out_of_the_summary_prompt(monkeypatch, tmp_path):
    model = use_fake_model(monkeypatch, tmp_path, GOOD_REPLIES)
    monkeypatch.setattr(run_full, "MAX_PROMPT_TOKENS", 5)
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    summary_messages = [c[1]["content"] for c in model.calls[0][0] if c[0]["content"] == SUMMARY.SYSTEM]
    assert all("The whole document is too long to show." in m for m in summary_messages)
    log = json.loads((tmp_path / "results" / "run_log.jsonl").read_text().splitlines()[-1])
    assert log["long_documents"] == 3


# ---- repair mode -------------------------------------------------------------


def enrich_with_a_failed_summary(monkeypatch, tmp_path, repair_replies):
    """Run enrich with a summary reply that fails, then swap in the replies for the repair."""
    first = dict(GOOD_REPLIES, **{SUMMARY.SYSTEM: "no json"})
    model = use_fake_model(monkeypatch, tmp_path, first)
    monkeypatch.setattr(run_full, "SOURCES", ["md"])
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    model.replies[SUMMARY.SYSTEM] = repair_replies
    model.calls.clear()
    return model


def read_md_result(tmp_path):
    return json.loads((tmp_path / "results" / "Acme" / "md" / "guide.json").read_text(encoding="utf-8"))[0]


def test_repair_fixes_a_reply_on_the_first_attempt(monkeypatch, tmp_path):
    model = enrich_with_a_failed_summary(monkeypatch, tmp_path, GOOD_REPLIES[SUMMARY.SYSTEM])
    run_full.repair(SUMMARY)
    record = read_md_result(tmp_path)
    assert record["enrichment"]["summary"] == "Boot space." and record["missing"] == [] and "failures" not in record
    assert record["repaired"]["fixed_by"] == "same prompt, temperature 0, longer reply limit (4096 tokens)"
    assert model.calls[0][1] == {"temperature": 0.0, "max_tokens": 4096} and len(model.calls) == 1


def test_repair_takes_the_first_good_reply_of_eight(monkeypatch, tmp_path):
    eight = ("bad",) * 2 + (GOOD_REPLIES[SUMMARY.SYSTEM],) * 6
    enrich_with_a_failed_summary(monkeypatch, tmp_path, ["still bad", eight])
    run_full.repair(SUMMARY)
    record = read_md_result(tmp_path)
    assert record["repaired"]["fixed_by"] == "temperature 0.5, attempt 3 of 8"
    assert record["repaired"]["first_failure"] == "no JSON object in the reply"
    assert record["repaired"]["first_raw_reply"] == "still bad"


def test_repair_keeps_the_failure_when_every_attempt_fails(monkeypatch, tmp_path):
    enrich_with_a_failed_summary(monkeypatch, tmp_path, "still bad")
    run_full.repair(SUMMARY)
    record = read_md_result(tmp_path)
    assert record["missing"] == [run_full.SUMMARY_FAILED] and "repaired" not in record
    assert record["failures"]["summary and questions"]["reason"] == "no JSON object in the reply (also failed on 8 more attempts)"
    log = json.loads((tmp_path / "results" / "run_log.jsonl").read_text().splitlines()[-1])
    assert log["mode"] == "repair" and log["chunks_to_repair"] == 1 and log["chunks_repaired"] == 0


def test_repair_with_nothing_to_repair_does_not_load_the_model(monkeypatch, tmp_path, capsys):
    use_fake_model(monkeypatch, tmp_path, GOOD_REPLIES)
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    monkeypatch.setattr(run_full, "load_model", no_model)
    run_full.repair(SUMMARY)
    assert "Nothing to repair. Not loading the model." in capsys.readouterr().out


def test_a_bad_related_reply_and_thinking_tags_are_counted(monkeypatch, tmp_path, capsys):
    replies = dict(GOOD_REPLIES, **{RELATED.SYSTEM: "<think>hmm</think> no json"})
    use_fake_model(monkeypatch, tmp_path, replies)
    monkeypatch.setattr(run_full, "SOURCES", ["md"])
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    record = read_md_result(tmp_path)
    assert record["missing"] == ["related words: bad reply"] and record["enrichment"]["related_words"] is None
    assert "thinking is NOT off" in capsys.readouterr().out


def test_a_chunk_file_with_no_document_is_skipped_with_a_warning(monkeypatch, tmp_path, capsys):
    use_fake_model(monkeypatch, tmp_path, GOOD_REPLIES)
    write_chunks(tmp_path / "chunks", "Acme/md/lost.json", [chunk("Some text.")])
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    assert not (tmp_path / "results" / "Acme" / "md" / "lost.json").exists()
    assert "WARNING: 1 chunk files have no document" in capsys.readouterr().out


def test_when_the_tokenizer_fails_a_rough_length_is_used(monkeypatch, tmp_path):
    model = use_fake_model(monkeypatch, tmp_path, GOOD_REPLIES)
    model.get_tokenizer = lambda: SimpleNamespace(encode=lambda text: 1 / 0)    # the tokenizer breaks
    monkeypatch.setattr(run_full, "MAX_PROMPT_TOKENS", 5)                       # 3 characters per token: 15 characters
    run_full.enrich(SUMMARY, KEYWORDS, RELATED)
    summary_messages = [c[1]["content"] for c in model.calls[0][0] if c[0]["content"] == SUMMARY.SYSTEM]
    assert all("The whole document is too long to show." in m for m in summary_messages)


def test_repair_skips_a_chunk_whose_document_is_gone(monkeypatch, tmp_path, capsys):
    enrich_with_a_failed_summary(monkeypatch, tmp_path, GOOD_REPLIES[SUMMARY.SYSTEM])
    (tmp_path / "document" / "Acme" / "md" / "Guide.md").unlink()
    monkeypatch.setattr(run_full, "load_model", no_model)
    run_full.repair(SUMMARY)
    out = capsys.readouterr().out
    assert "NO DOCUMENT FOUND: Acme/md/guide.json" in out and "Nothing to repair" in out
    assert read_md_result(tmp_path)["missing"] == [run_full.SUMMARY_FAILED]      # left as it was


def test_repair_leaves_out_a_too_long_document(monkeypatch, tmp_path):
    model = enrich_with_a_failed_summary(monkeypatch, tmp_path, GOOD_REPLIES[SUMMARY.SYSTEM])
    monkeypatch.setattr(run_full, "MAX_PROMPT_TOKENS", 5)
    run_full.repair(SUMMARY)
    (conversation,) = model.calls[0][0]
    assert "The whole document is too long to show." in conversation[1]["content"]
    assert read_md_result(tmp_path)["missing"] == []


def test_repair_uses_a_rough_length_when_the_tokenizer_fails(monkeypatch, tmp_path):
    model = enrich_with_a_failed_summary(monkeypatch, tmp_path, GOOD_REPLIES[SUMMARY.SYSTEM])
    model.get_tokenizer = lambda: SimpleNamespace(encode=lambda text: 1 / 0)
    monkeypatch.setattr(run_full, "MAX_PROMPT_TOKENS", 5)
    run_full.repair(SUMMARY)
    (conversation,) = model.calls[0][0]
    assert "The whole document is too long to show." in conversation[1]["content"]


@pytest.mark.parametrize("folder, mistral", [("Qwen2.5-32B-Instruct", False),
                                             ("Mistral-Small-3.2-24B-Instruct-2506", True)])
def test_load_model_uses_the_settings_of_the_scored_runs(monkeypatch, tmp_path, folder, mistral):
    made = {}

    class StandInLLM:
        def __init__(self, **settings):
            made.update(settings)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.0-test", LLM=StandInLLM))
    monkeypatch.setattr(run_full, "MODEL_PATH", tmp_path / folder)
    llm, seconds, version = run_full.load_model()
    assert isinstance(llm, StandInLLM) and version == "0.0-test" and seconds >= 0
    assert made["model"] == str(tmp_path / folder) and made["dtype"] == "bfloat16"
    assert made["max_model_len"] == 32768 and made["enable_prefix_caching"] is True
    assert (made.get("tokenizer_mode") == "mistral") == mistral
