"""Tests for the fresh judge run (src/app/judge.py), with stand-in judge models: no API call is made."""

import json
import os
import subprocess
import sys
import urllib.error
from types import SimpleNamespace

import pytest

from src.app import judge


class FakeMB:
    """Stand-in for make_answer_batches: the answers come from a dict."""

    def __init__(self, answers):
        self.answers = answers

    def load_answers(self, names, question_ids):
        return self.answers, {}

    def collect(self, names, answers, qid):
        texts, written_by, no_answer = {}, {}, []
        for name in names:
            text = answers[name][qid]
            if text == "I could not find the answer in the provided documents.":
                no_answer.append(name)
                continue
            same = text.lower()
            texts.setdefault(same, text)
            written_by.setdefault(same, []).append(name)
        return texts, written_by, no_answer


INFO = {"type": "simple", "question": "What colour?", "supporting_facts": [{"text": "It is blue."}]}
SETS = ["md/Qwen3-8B/plain_chunks_filtered", "md/Qwen3-8B/chunks_with_path_filtered",
        "docx/Qwen2.5-7B-Instruct/enriched_chunks_docx_filtered_reranked"]


def reply_all(label):
    """A stand-in judge that gives every answer id in the question the same label."""
    def ask(judge_name, text):
        ids = [line.split()[2] for line in text.splitlines() if line.startswith("----- ANSWER")]
        return json.dumps({"labels": [{"aid": aid, "label": label} for aid in ids]})
    return ask


# ---------- choosing the judge ----------

def test_known_judges_pass():
    for name in judge.CLAUDE_JUDGES + ["ollama:qwen3:8b"]:
        judge.check_judge(name)


@pytest.mark.parametrize("name", ["gpt-5", "claude-opus-5-5-20260401", "ollama:", ""])
def test_unknown_judge_stops(name):
    with pytest.raises(SystemExit, match="Unknown judge"):
        judge.check_judge(name)


# ---------- reading the reply ----------

def test_read_reply_good():
    text = json.dumps({"labels": [{"aid": "a1", "label": "correct"}, {"aid": "a2", "label": "partly"}]})
    assert judge.read_reply(text, ["a1", "a2"]) == {"a1": "correct", "a2": "partly"}


def test_read_reply_ignores_extra_ids():
    text = json.dumps({"labels": [{"aid": "a1", "label": "wrong"}, {"aid": "a9", "label": "correct"}]})
    assert judge.read_reply(text, ["a1"]) == {"a1": "wrong"}


@pytest.mark.parametrize("text, message", [
    ("not json", "not JSON"),
    (json.dumps({"labels": [{"aid": "a1", "label": "maybe"}]}), "no good label for a1"),
    (json.dumps({"labels": []}), "no good label for a1"),
    (json.dumps({}), "no good label for a1"),
])
def test_read_reply_bad(text, message):
    with pytest.raises(ValueError, match=message):
        judge.read_reply(text, ["a1"])


# ---------- one question ----------

def test_question_text_layout():
    text = judge.question_text("q0001", INFO, [("a1", "Blue."), ("a2", "Red.")])
    assert text.startswith("QUESTION q0001 (simple): What colour?")
    assert "[F1] It is blue." in text
    assert "----- ANSWER a2 -----\nRed." in text


def test_judge_question_merges_copies_and_marks_no_answer(monkeypatch):
    answers = {SETS[0]: {"q1": "Blue."}, SETS[1]: {"q1": "blue."},
               SETS[2]: {"q1": "I could not find the answer in the provided documents."}}
    seen = []

    def ask(judge_name, text):
        seen.append(text)
        return reply_all("correct")(judge_name, text)

    monkeypatch.setattr(judge, "ask_judge", ask)
    labels = judge.judge_question("claude-haiku-5-5", "q1", INFO, SETS, answers, FakeMB(answers), judge.random.Random(1))
    assert labels == {SETS[0]: "correct", SETS[1]: "correct", SETS[2]: "no_answer"}
    assert seen[0].count("----- ANSWER") == 1                  # the same text is judged once


def test_judge_question_with_only_no_answers_asks_nobody(monkeypatch):
    answers = {SETS[0]: {"q1": "I could not find the answer in the provided documents."}}
    monkeypatch.setattr(judge, "ask_judge", lambda *a: pytest.fail("the judge should not be asked"))
    labels = judge.judge_question("claude-haiku-5-5", "q1", INFO, SETS[:1], answers, FakeMB(answers), judge.random.Random(1))
    assert labels == {SETS[0]: "no_answer"}


def test_judge_question_retries_once(monkeypatch):
    answers = {SETS[0]: {"q1": "Blue."}}
    replies = iter(["oops", None])

    def ask(judge_name, text):
        reply = next(replies)
        return reply if reply else reply_all("wrong")(judge_name, text)

    monkeypatch.setattr(judge, "ask_judge", ask)
    labels = judge.judge_question("claude-haiku-5-5", "q1", INFO, SETS[:1], answers, FakeMB(answers), judge.random.Random(1))
    assert labels == {SETS[0]: "wrong"}


def test_judge_question_gives_up_after_two_bad_replies(monkeypatch):
    answers = {SETS[0]: {"q1": "Blue."}}
    monkeypatch.setattr(judge, "ask_judge", lambda *a: "oops")
    with pytest.raises(ValueError, match="q1: the reply is not JSON"):
        judge.judge_question("claude-haiku-5-5", "q1", INFO, SETS[:1], answers, FakeMB(answers), judge.random.Random(1))


# ---------- the run ----------

def test_pick_questions_is_fixed_and_sorted():
    ids = [f"q{i:04d}" for i in range(1, 51)]
    first = judge.pick_questions(ids, "10")
    assert first == judge.pick_questions(list(reversed(ids)), "10")
    assert first == sorted(first) and len(first) == 10
    assert judge.pick_questions(ids, "all") == ids
    assert judge.pick_questions(ids, "999") == ids
    with pytest.raises(SystemExit, match="at least 1"):
        judge.pick_questions(ids, "0")


def test_run_folder_is_safe():
    assert judge.run_folder("ollama:qwen3:8b").name == "ollama_qwen3_8b"
    assert judge.run_folder("claude-opus-5-5").name == "claude-opus-5-5"


def fake_run_setup(tmp_path, monkeypatch, ask):
    """A run over 3 questions and 2 answer sets, with stand-ins for the files and the judge."""
    answers = {SETS[0]: {"q1": "Blue.", "q2": "Red.", "q3": "Blue."},
               SETS[1]: {"q1": "Blue.", "q2": "Blue.", "q3": "Green."}}
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"questions": [dict(INFO, id=q) for q in ["q1", "q2", "q3"]]}))
    monkeypatch.setattr(judge, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(judge, "batch_helpers", lambda: FakeMB(answers))
    monkeypatch.setattr(judge, "answer_set_names", lambda: SETS[:2])
    monkeypatch.setattr(judge, "ask_judge", ask)
    published = {SETS[0]: {"q1": "correct", "q2": "wrong", "q3": "correct"},
                 SETS[1]: {"q1": "correct", "q2": "correct", "q3": "partly"}}
    monkeypatch.setattr(judge, "published_labels", lambda: published)
    return facts


def test_run_writes_labels_and_scores(tmp_path, monkeypatch):
    facts = fake_run_setup(tmp_path, monkeypatch, reply_all("correct"))
    folder = judge.run_fresh_judge("claude-haiku-5-5", "all", facts)
    labels = json.loads((folder / "labels.json").read_text())
    assert sorted(labels) == ["q1", "q2", "q3"]
    scores = json.loads((folder / "scores.json").read_text())
    assert scores["questions"] == 3 and scores["skipped"] == []
    overall = [r for r in scores["rows"] if r["kind"] == "all"][0]
    assert overall["fresh"] == 100.0
    assert overall["published"] == pytest.approx(round(100 * 4.5 / 6, 1))
    assert overall["same_label"] == pytest.approx(round(100 * 4 / 6, 1))
    models = {r["name"] for r in scores["rows"] if r["kind"] == "model"}
    assert models == {"Qwen3-8B"}


def test_run_continues_where_it_stopped(tmp_path, monkeypatch):
    facts = fake_run_setup(tmp_path, monkeypatch, reply_all("correct"))
    judge.run_fresh_judge("claude-haiku-5-5", "all", facts)
    monkeypatch.setattr(judge, "ask_judge", lambda *a: pytest.fail("finished questions are not judged again"))
    judge.run_fresh_judge("claude-haiku-5-5", "all", facts)


def test_run_skips_a_question_the_judge_cannot_label(tmp_path, monkeypatch):
    def ask(judge_name, text):
        return "oops" if "q2" in text else reply_all("wrong")(judge_name, text)

    facts = fake_run_setup(tmp_path, monkeypatch, ask)
    folder = judge.run_fresh_judge("claude-haiku-5-5", "all", facts)
    scores = json.loads((folder / "scores.json").read_text())
    assert scores["questions"] == 2
    assert len(scores["skipped"]) == 1 and "q2" in scores["skipped"][0]


def test_run_with_missing_facts_file_stops(tmp_path, monkeypatch):
    fake_run_setup(tmp_path, monkeypatch, reply_all("correct"))
    with pytest.raises(SystemExit, match="Missing file"):
        judge.run_fresh_judge("claude-haiku-5-5", "all", tmp_path / "nope.json")


def test_answer_set_names_on_empty_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "ANSWERS", tmp_path)
    with pytest.raises(SystemExit, match="No answer sets"):
        judge.answer_set_names()


# ---------- the Claude client (stand-in anthropic module) ----------

class FakeAnthropicModule:
    """A stand-in for the anthropic package that records the requests."""

    class AuthenticationError(Exception):
        pass

    class NotFoundError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    class CredentialsError(Exception):
        pass

    class APIStatusError(Exception):
        def __init__(self, message, status_code):
            super().__init__(message)
            self.message = message
            self.status_code = status_code

    def __init__(self, stop_reason="end_turn", text='{"labels": []}', error=None, client_error=None, blocks=None):
        self.calls = []
        module = self
        if blocks is None:
            blocks = [SimpleNamespace(type="text", text=text)]      # the reply's content: one text block

        class Messages:
            def __init__(self, beta):
                self.beta = beta

            def create(self, **request):
                module.calls.append((self.beta, request))
                if error:
                    raise error
                return SimpleNamespace(stop_reason=stop_reason, content=blocks)

        class Client:
            def __init__(self):
                if client_error:
                    raise client_error
                self.messages = Messages(False)
                self.beta = SimpleNamespace(messages=Messages(True))

        self.Anthropic = Client


def test_claude_opus_uses_the_server_fallback(monkeypatch):
    fake = FakeAnthropicModule(text='{"labels": [{"aid": "a1", "label": "correct"}]}')
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    assert "correct" in judge.ask_claude("claude-opus-5-5", "question")
    beta, request = fake.calls[0]
    assert beta and request["fallbacks"] == "default"
    assert request["output_config"]["format"]["schema"] == judge.REPLY_SCHEMA
    assert request["system"] == judge.JUDGE_RULES


def test_claude_haiku_uses_the_plain_call(monkeypatch):
    fake = FakeAnthropicModule()
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    judge.ask_claude("claude-haiku-5-5", "question")
    beta, request = fake.calls[0]
    assert not beta and "fallbacks" not in request


def test_claude_refusal_is_a_skipped_question(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", FakeAnthropicModule(stop_reason="refusal"))
    with pytest.raises(ValueError, match="declined"):
        judge.ask_claude("claude-haiku-5-5", "question")


@pytest.mark.parametrize("error_name, message", [
    ("AuthenticationError", "credentials"), ("NotFoundError", "does not know"), ("APIConnectionError", "Could not reach"),
])
def test_claude_errors_stop_with_a_message(monkeypatch, error_name, message):
    error = getattr(FakeAnthropicModule, error_name)()
    monkeypatch.setitem(sys.modules, "anthropic", FakeAnthropicModule(error=error))
    with pytest.raises(SystemExit, match=message):
        judge.ask_claude("claude-haiku-5-5", "question")


def test_claude_without_any_key_stops_with_a_message(monkeypatch):
    error = TypeError('"Could not resolve authentication method. Expected one of api_key, auth_token, or credentials to be set."')
    monkeypatch.setitem(sys.modules, "anthropic", FakeAnthropicModule(error=error))
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY=<your key>"):
        judge.ask_claude("claude-haiku-5-5", "question")


def test_claude_other_type_errors_are_not_hidden(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", FakeAnthropicModule(error=TypeError("unexpected keyword")))
    with pytest.raises(TypeError, match="unexpected keyword"):
        judge.ask_claude("claude-haiku-5-5", "question")


def test_claude_unusable_sign_in_stops_with_a_message(monkeypatch):
    error = FakeAnthropicModule.CredentialsError("Config file not found at /home/me/.config/anthropic/configs/default.json.")
    monkeypatch.setitem(sys.modules, "anthropic", FakeAnthropicModule(client_error=error))
    with pytest.raises(SystemExit, match="could not use your sign-in: Config file not found"):
        judge.ask_claude("claude-haiku-5-5", "question")


def test_claude_other_api_error_stops_with_its_message(monkeypatch):
    error = FakeAnthropicModule.APIStatusError("Your credit balance is too low to access the Anthropic API.", 400)
    monkeypatch.setitem(sys.modules, "anthropic", FakeAnthropicModule(error=error))
    with pytest.raises(SystemExit, match=r"\(400\): Your credit balance is too low"):
        judge.ask_claude("claude-haiku-5-5", "question")


@pytest.mark.parametrize("broken_sign_in, message", [
    (False, "No Anthropic API key found"),
    (True, "could not use your sign-in"),
])
def test_real_client_without_a_key_stops_with_a_message(tmp_path, broken_sign_in, message):
    """The real anthropic package with no key: no sign-in at all, or a sign-in folder with nothing in it."""
    pytest.importorskip("anthropic")
    # A bare environment: no key, an empty home (so no `ant auth login` profile), and an address
    # nobody listens on, so that nothing could leave this machine even if a credential were found.
    environment = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path),
                   "ANTHROPIC_BASE_URL": "http://127.0.0.1:9"}
    if broken_sign_in:
        environment["ANTHROPIC_CONFIG_DIR"] = str(tmp_path)
    code = "from src.app import judge; judge.ask_claude('claude-haiku-5-5', 'question')"
    result = subprocess.run([sys.executable, "-c", code], cwd=judge.ROOT, env=environment,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 1
    assert message in result.stderr and "Traceback" not in result.stderr


# ---------- the Ollama client (stand-in urlopen) ----------

class FakeResponse:
    def __init__(self, data):
        self.data = data

    def read(self):
        return json.dumps(self.data).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_ollama_request(monkeypatch):
    sent = {}

    def urlopen(request, timeout):
        sent["url"] = request.full_url
        sent["body"] = json.loads(request.data)
        return FakeResponse({"message": {"content": '{"labels": []}'}})

    monkeypatch.setenv("OLLAMA_HOST", "myhost:1234")
    monkeypatch.setattr(judge.urllib.request, "urlopen", urlopen)
    assert judge.ask_judge("ollama:qwen3:8b", "question") == '{"labels": []}'
    assert sent["url"] == "http://myhost:1234/api/chat"
    assert sent["body"]["model"] == "qwen3:8b" and sent["body"]["format"] == judge.REPLY_SCHEMA


def test_ollama_empty_host_means_this_machine(monkeypatch):
    sent = {}

    def urlopen(request, timeout):
        sent["url"] = request.full_url
        return FakeResponse({"message": {"content": '{"labels": []}'}})

    monkeypatch.setenv("OLLAMA_HOST", "")
    monkeypatch.setattr(judge.urllib.request, "urlopen", urlopen)
    judge.ask_ollama("qwen3:8b", "question")
    assert sent["url"] == "http://localhost:11434/api/chat"


def test_ollama_unreachable_stops(monkeypatch):
    def urlopen(request, timeout):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(judge.urllib.request, "urlopen", urlopen)
    with pytest.raises(SystemExit, match="Could not reach Ollama"):
        judge.ask_ollama("qwen3:8b", "question")


def test_ollama_missing_model_stops(monkeypatch):
    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "not found", {}, None)

    monkeypatch.setattr(judge.urllib.request, "urlopen", urlopen)
    with pytest.raises(SystemExit, match="ollama pull qwen3:8b"):
        judge.ask_ollama("qwen3:8b", "question")


# ---------- smaller parts ----------

def test_batch_helpers_are_the_judge_scripts_own(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))       # the helper adds the judge folder; undo it after
    helpers = judge.batch_helpers()
    assert helpers.__file__.endswith("make_answer_batches.py")
    assert callable(helpers.load_answers) and callable(helpers.collect)


def test_a_missing_anthropic_package_stops_with_the_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)    # makes `import anthropic` fail
    with pytest.raises(SystemExit, match="pip install anthropic"):
        judge.ask_claude("claude-haiku-5-5", "question")


def test_a_claude_reply_without_text_is_a_skipped_question(monkeypatch):
    thinking_only = [SimpleNamespace(type="thinking", thinking="")]
    monkeypatch.setitem(sys.modules, "anthropic", FakeAnthropicModule(blocks=thinking_only))
    with pytest.raises(ValueError, match="no text"):
        judge.ask_claude("claude-haiku-5-5", "question")


def test_ollama_other_errors_stop_with_the_code(monkeypatch):
    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 500, "server error", {}, None)

    monkeypatch.setattr(judge.urllib.request, "urlopen", urlopen)
    with pytest.raises(SystemExit, match=r"Ollama answered with an error \(500\)"):
        judge.ask_ollama("qwen3:8b", "question")


def test_a_claude_model_goes_to_claude(monkeypatch):
    monkeypatch.setattr(judge, "ask_claude", lambda model, text: f"{model} | {text}")
    assert judge.ask_judge("claude-haiku-5-5", "question") == "claude-haiku-5-5 | question"


def test_answer_set_names_are_format_model_collection(tmp_path, monkeypatch):
    for name in ["md/Qwen3-8B/plain_chunks_top5_answers.json", "docx/Qwen3-8B/chunks_with_path_top5_answers.json",
                 "md/Qwen3-8B/run_log.json"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(judge, "ANSWERS", tmp_path)
    assert judge.answer_set_names() == ["docx/Qwen3-8B/chunks_with_path_top5", "md/Qwen3-8B/plain_chunks_top5"]


def test_share_is_out_of_100_and_none_for_no_points():
    assert judge.share([]) is None
    assert judge.share([1, 0.5, 0, 1]) == 62.5
