"""Tests for main() of the three step scripts: the runs that enriched the 50 test chunks with each
of the four models (experiments/enrichment/).

vLLM is swapped for a fake module whose model gives fixed replies, and every folder points into a
temporary folder, so the whole run is tested without a GPU.
"""

import json
import sys
from types import SimpleNamespace

import pytest

from src.enrichment import run_full

REPLIES = {
    "summary": '{"summary": "Boot space.", "questions": ["How big is the boot?"]}',
    "keywords": '{"keywords": ["boot", "trunk"]}',
    "related": '{"related_words": ["trunk", "boot"]}',
}


class FakeLLM:
    """Stands in for vllm.LLM. Every conversation gets the same reply."""

    reply = ""
    calls = 0

    def __init__(self, **settings):
        self.settings = settings

    def chat(self, conversations, params, use_tqdm=False, chat_template_kwargs=None):
        FakeLLM.calls += 1
        return [SimpleNamespace(prompt_token_ids=[1, 2], outputs=[SimpleNamespace(text=FakeLLM.reply, token_ids=[1])])
                for _ in conversations]


def set_up(monkeypatch, tmp_path, key, reply=None, write_document=True):
    """Load a fresh copy of one step script and point it at small files in tmp_path."""
    module = run_full.load_script(key)
    FakeLLM.reply = REPLIES[key] if reply is None else reply
    FakeLLM.calls = 0
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="fake", LLM=FakeLLM,
                                                             SamplingParams=lambda **settings: settings))
    chunks_dir, out_dir = tmp_path / "chunks", tmp_path / "results" / "Qwen2.5-32B-Instruct"
    monkeypatch.setattr(module, "CHUNKS_DIR", chunks_dir)
    monkeypatch.setattr(module, "OUT_DIR", out_dir)
    monkeypatch.setattr(module, "MODEL_PATH", tmp_path / "Qwen2.5-32B-Instruct")
    monkeypatch.setattr(module, "SAMPLE_FILE", tmp_path / "sample50.json")
    if hasattr(module, "DOCS_DIR"):
        monkeypatch.setattr(module, "DOCS_DIR", tmp_path / "document")

    chunk_file = chunks_dir / "Acme" / "md" / "guide.json"
    chunk_file.parent.mkdir(parents=True)
    chunk_file.write_text(json.dumps([
        {"id": "a_1", "text": "The boot holds 400 litres.", "path": "Guide > Cargo"},
        {"id": "a_2", "text": "Not in the sample.", "path": "Guide > Other"},
    ]))
    if write_document:
        document = tmp_path / "document" / "Acme" / "md" / "Guide.md"
        document.parent.mkdir(parents=True)
        document.write_text("# Guide\nThe boot holds 400 litres.")
    (tmp_path / "sample50.json").write_text(json.dumps({"chunks": [{"file": "Acme/md/guide.json", "id": "a_1"}]}))
    return module, out_dir


def results(out_dir):
    return json.loads((out_dir / "Acme" / "md" / "guide.json").read_text())


# ============================================================================
# GROUP 1: a normal run of each step
# ============================================================================


def test_the_summary_step_saves_only_the_sample_chunks(monkeypatch, tmp_path):
    module, out_dir = set_up(monkeypatch, tmp_path, "summary")
    module.main()
    assert results(out_dir) == [{"id": "a_1", "summary": "Boot space.", "questions": ["How big is the boot?"]}]
    info = json.loads((out_dir / "run_info.json").read_text())
    assert info["chunks"] == 1 and info["documents"] == 1 and info["bad_replies"] == 0


def test_the_keyword_step_applies_the_check(monkeypatch, tmp_path):
    module, out_dir = set_up(monkeypatch, tmp_path, "keywords")
    module.main()
    assert results(out_dir) == [{"id": "a_1", "keywords": ["boot"], "dropped_keywords": ["trunk"]}]


def test_the_related_words_step_applies_the_check(monkeypatch, tmp_path):
    module, out_dir = set_up(monkeypatch, tmp_path, "related")
    module.main()
    assert results(out_dir) == [{"id": "a_1", "related_words": ["trunk"], "dropped_related_words": ["boot"]}]


@pytest.mark.parametrize("key", ["summary", "keywords", "related"])
def test_a_bad_reply_is_kept_and_counted(monkeypatch, tmp_path, key):
    module, out_dir = set_up(monkeypatch, tmp_path, key, reply="<think>hmm</think> no json")
    module.main()
    assert results(out_dir)[0]["raw_reply"] == "<think>hmm</think> no json"
    info = json.loads((out_dir / "run_info.json").read_text())
    assert info["bad_replies"] == 1 and info["think_tags"] == 1


@pytest.mark.parametrize("key", ["summary", "keywords", "related"])
def test_qwen3_gets_thinking_switched_off_and_mistral_its_own_format(monkeypatch, tmp_path, key):
    module, _ = set_up(monkeypatch, tmp_path, key)
    seen = {}
    original_chat = FakeLLM.chat

    def chat(self, conversations, params, use_tqdm=False, chat_template_kwargs=None):
        seen["template"], seen["settings"] = chat_template_kwargs, self.settings
        return original_chat(self, conversations, params)

    monkeypatch.setattr(FakeLLM, "chat", chat)
    monkeypatch.setattr(module, "MODEL_PATH", tmp_path / "Qwen3-32B")
    monkeypatch.setattr(module, "OUT_DIR", tmp_path / "out_qwen3")
    module.main()
    assert seen["template"] == {"enable_thinking": False}
    monkeypatch.setattr(module, "MODEL_PATH", tmp_path / "Mistral-Small-3.2-24B-Instruct-2506")
    monkeypatch.setattr(module, "OUT_DIR", tmp_path / "out_mistral")
    module.main()
    assert seen["template"] is None and seen["settings"]["tokenizer_mode"] == "mistral"


# ============================================================================
# GROUP 2: negative cases: each stops before the model loads, with a clear message
# ============================================================================


@pytest.mark.parametrize("key", ["summary", "keywords", "related"])
def test_a_missing_sample_file_is_named(monkeypatch, tmp_path, key):
    module, _ = set_up(monkeypatch, tmp_path, key)
    (tmp_path / "sample50.json").unlink()
    with pytest.raises(SystemExit, match="sample file not found: .*sample50.json"):
        module.main()
    assert FakeLLM.calls == 0


@pytest.mark.parametrize("key", ["summary", "keywords", "related"])
def test_a_sample_whose_chunk_files_are_missing_stops_before_the_model(monkeypatch, tmp_path, key, capsys):
    module, _ = set_up(monkeypatch, tmp_path, key)
    (tmp_path / "sample50.json").write_text(json.dumps({"chunks": [{"file": "Acme/md/lost.json", "id": "x"}]}))
    with pytest.raises(SystemExit, match="no sample chunks found"):
        module.main()
    assert FakeLLM.calls == 0
    out = capsys.readouterr().out
    assert "NO CHUNK FILE FOUND" in out or "NO DOCUMENT FOUND" in out


def test_the_summary_step_skips_a_chunk_file_without_its_document(monkeypatch, tmp_path, capsys):
    module, _ = set_up(monkeypatch, tmp_path, "summary", write_document=False)
    with pytest.raises(SystemExit, match="no sample chunks found"):
        module.main()
    assert "NO DOCUMENT FOUND: Acme / guide.json" in capsys.readouterr().out


@pytest.mark.parametrize("key, reply, count", [
    ("keywords", '{"keywords": ["trunk"]}', "chunks_without_keywords"),            # trunk is not in the chunk
    ("related", '{"related_words": ["boot"]}', "chunks_without_related_words"),    # boot is already in it
])
def test_a_chunk_left_with_no_words_is_counted(monkeypatch, tmp_path, key, reply, count):
    module, out_dir = set_up(monkeypatch, tmp_path, key, reply=reply)
    module.main()
    assert json.loads((out_dir / "run_info.json").read_text())[count] == 1


def test_the_summary_step_skips_a_missing_chunk_file_that_has_a_document(monkeypatch, tmp_path, capsys):
    module, out_dir = set_up(monkeypatch, tmp_path, "summary")
    (tmp_path / "document" / "Acme" / "md" / "Lost.md").write_text("# Lost\nGone.")
    (tmp_path / "sample50.json").write_text(json.dumps({"chunks": [
        {"file": "Acme/md/guide.json", "id": "a_1"}, {"file": "Acme/md/lost.json", "id": "x"}]}))
    module.main()
    assert "NO CHUNK FILE FOUND" in capsys.readouterr().out
    assert [item["id"] for item in results(out_dir)] == ["a_1"]
