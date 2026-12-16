"""Tests for src/answering/run_answer.py, without a GPU.

vLLM is swapped for a fake module whose model gives fixed replies and records how it was loaded
and called. The model folder, the input file and the results go to a temporary folder, so the
tests never touch the real data.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.answering import run_answer


# ---- helpers used by the tests ---------------------------------------------


def chunk(rank, chunk_id):
    return {"rank": rank, "chunk_id": chunk_id, "company": "Acme", "doc_key": "guide",
            "path": "Guide > Setup", "text": "Text of " + chunk_id, "distance": 0.1}


def question(qid, text="How do I log in?"):
    return {"id": qid, "company": "Acme", "type": "simple", "question": text, "supporting_facts": ["x"],
            "retrieved": [chunk(1, qid + "-c1"), chunk(2, qid + "-c2")]}


def write_input(folder, questions, collection="plain_chunks_filtered"):
    file = folder / "input.json"
    file.write_text(json.dumps({"collection": collection, "top_k": 5, "questions": questions}), encoding="utf-8")
    return file


class FakeLLM:
    """Stand-in for vllm.LLM. Replies with the reply set for the question, or 'Answer to <question>'."""

    loads = []          # the settings of every model load
    calls = []          # the chat_template_kwargs of every chat call
    replies = {}        # question text -> (text, finish_reason)
    fail_on_call = None # raise on this chat call (1 = the first), to stand in for a cut-off job
    drop_on_call = None # give one reply too few on this chat call

    def __init__(self, model, **settings):
        FakeLLM.loads.append({"model": model, **settings})

    def chat(self, conversations, params, use_tqdm, chat_template_kwargs):
        FakeLLM.calls.append({"conversations": conversations, "params": params, "template": chat_template_kwargs})
        if FakeLLM.fail_on_call == len(FakeLLM.calls):
            raise RuntimeError("job cut off")
        outputs = []
        for system, user in conversations:
            text = user["content"].splitlines()[0].removeprefix("Question: ")
            reply, finish = FakeLLM.replies.get(text, ("Answer to " + text + " (Sources: [1])", "stop"))
            outputs.append(SimpleNamespace(prompt_token_ids=[0] * 10,
                                           outputs=[SimpleNamespace(text="  " + reply + "\n", finish_reason=finish,
                                                                    token_ids=[0] * 3)]))
        if FakeLLM.drop_on_call == len(FakeLLM.calls):
            outputs = outputs[:-1]
        return outputs


@pytest.fixture
def job(monkeypatch, tmp_path):
    """A model folder, an input file with 3 questions, a results folder and the fake vLLM."""
    FakeLLM.loads, FakeLLM.calls, FakeLLM.replies, FakeLLM.fail_on_call, FakeLLM.drop_on_call = [], [], {}, None, None
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.0-fake", LLM=FakeLLM,
                                                             SamplingParams=lambda **settings: settings))
    model = tmp_path / "models" / "Qwen2.5-32B-Instruct"
    model.mkdir(parents=True)
    monkeypatch.setattr(run_answer, "MODEL_PATH", model)
    monkeypatch.setattr(run_answer, "INPUT_FILE",
                        write_input(tmp_path, [question("q0001", "Q one?"), question("q0002", "Q two?"),
                                               question("q0003", "Q three?")]))
    monkeypatch.setattr(run_answer, "OUT_ROOT", tmp_path / "results")
    return SimpleNamespace(folder=tmp_path / "results" / model.name, tmp=tmp_path)


def answers_file(job):
    return json.loads((job.folder / "plain_chunks_filtered_answers.json").read_text(encoding="utf-8"))


def run_log(job):
    return [json.loads(line) for line in (job.folder / "run_log.jsonl").read_text().splitlines()]


# ============================================================================
# GROUP 1: the prompt and the answer record
# ============================================================================


def test_the_user_message_is_the_question_then_each_passage_with_where_it_comes_from():
    message = run_answer.make_user_message(question("q0001"))
    assert message.splitlines() == [
        "Question: How do I log in?", "", "Passages:",
        "", "[1] Company: Acme | Document: guide | Section: Guide > Setup", "Text of q0001-c1",
        "", "[2] Company: Acme | Document: guide | Section: Guide > Setup", "Text of q0001-c2"]


def test_the_rules_name_the_exact_no_answer_sentence_and_ask_for_sources():
    assert f'reply with exactly: "{run_answer.NO_ANSWER}"' in run_answer.SYSTEM
    assert "(Sources: [1], [3])" in run_answer.SYSTEM


def test_an_answer_record_keeps_the_question_the_trimmed_answer_and_the_chunk_ids():
    output = SimpleNamespace(outputs=[SimpleNamespace(text="  Use the portal. \n", finish_reason="stop")])
    record = run_answer.make_answer(question("q0007"), output)
    assert record == {"id": "q0007", "company": "Acme", "type": "simple", "question": "How do I log in?",
                      "answer": "Use the portal.", "finish_reason": "stop",
                      "retrieved_chunk_ids": ["q0007-c1", "q0007-c2"]}


def test_save_json_leaves_no_temporary_file(tmp_path):
    run_answer.save_json(tmp_path / "a" / "out.json", {"answers": []})
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["out.json"]


# ============================================================================
# GROUP 2: a full job
# ============================================================================


def test_a_job_answers_every_question_in_order_and_logs_the_run(job):
    run_answer.main()
    data = answers_file(job)
    assert data["model"] == "Qwen2.5-32B-Instruct" and data["collection"] == "plain_chunks_filtered"
    assert [a["id"] for a in data["answers"]] == ["q0001", "q0002", "q0003"]
    assert data["answers"][0]["answer"] == "Answer to Q one? (Sources: [1])"
    log, = run_log(job)
    assert log["answered_by_this_job"] == 3 and log["answered_by_earlier_jobs"] == 0
    assert log["prompt_tokens"] == 30 and log["new_tokens"] == 9 and log["vllm"] == "0.0-fake"
    assert not (job.folder / "plain_chunks_filtered_answers.partial.json").exists()


def test_every_question_gets_the_same_rules_and_greedy_settings(job):
    run_answer.main()
    call, = FakeLLM.calls
    assert all(system == {"role": "system", "content": run_answer.SYSTEM} for system, _ in call["conversations"])
    assert call["params"] == {"temperature": 0.0, "max_tokens": run_answer.MAX_NEW_TOKENS}
    load, = FakeLLM.loads
    assert load["dtype"] == "bfloat16" and load["max_model_len"] == 32768


def test_answers_are_saved_after_every_batch(job, monkeypatch):
    monkeypatch.setattr(run_answer, "BATCH_SIZE", 2)
    FakeLLM.fail_on_call = 2                                     # the job is cut off in the second batch
    with pytest.raises(RuntimeError):
        run_answer.main()
    partial = json.loads((job.folder / "plain_chunks_filtered_answers.partial.json").read_text())
    assert [a["id"] for a in partial["answers"]] == ["q0001", "q0002"]


def test_the_next_job_answers_only_what_is_left(job, monkeypatch):
    monkeypatch.setattr(run_answer, "BATCH_SIZE", 2)
    FakeLLM.fail_on_call = 2
    with pytest.raises(RuntimeError):
        run_answer.main()
    FakeLLM.fail_on_call = None
    FakeLLM.calls = []

    run_answer.main()
    asked = [user["content"].splitlines()[0] for _, user in FakeLLM.calls[0]["conversations"]]
    assert asked == ["Question: Q three?"]
    assert [a["id"] for a in answers_file(job)["answers"]] == ["q0001", "q0002", "q0003"]
    assert run_log(job)[-1]["answered_by_earlier_jobs"] == 2


def test_a_finished_answers_file_stops_the_job_before_the_model_loads(job, capsys):
    run_answer.main()
    FakeLLM.loads = []
    run_answer.main()
    assert FakeLLM.loads == []
    assert "already exists. Nothing to do. Not loading the model." in capsys.readouterr().out


def test_cut_off_answers_no_answers_and_think_tags_are_counted(job, capsys):
    FakeLLM.replies = {"Q one?": ("1. Step one\n2. Step", "length"),
                       "Q two?": (run_answer.NO_ANSWER, "stop"),
                       "Q three?": ("<think>hmm</think> Yes.", "stop")}
    run_answer.main()
    log, = run_log(job)
    assert (log["cut_off"], log["no_answer"], log["think_tags"]) == (1, 1, 1)
    assert "WARNING: some answers contain thinking tags" in capsys.readouterr().out


# ============================================================================
# GROUP 3: settings that depend on the model
# ============================================================================


@pytest.mark.parametrize("name, template, extra", [
    ("Qwen3-32B", {"enable_thinking": False}, {}),
    ("Qwen3-30B-A3B", {"enable_thinking": False}, {}),
    ("Mistral-Small-3.2-24B-Instruct-2506", None,
     {"tokenizer_mode": "mistral", "config_format": "mistral", "load_format": "mistral"}),
    ("Qwen2.5-7B-Instruct", None, {}),
])
def test_qwen3_has_thinking_off_and_mistral_uses_its_own_format(job, monkeypatch, name, template, extra):
    model = job.tmp / "models" / name
    model.mkdir(exist_ok=True)
    monkeypatch.setattr(run_answer, "MODEL_PATH", model)
    run_answer.main()
    assert FakeLLM.calls[0]["template"] == template
    load = FakeLLM.loads[0]
    assert {k: load[k] for k in extra} == extra
    if not extra:
        assert "tokenizer_mode" not in load


# ============================================================================
# GROUP 4: bad settings and bad input stop the job before the model loads
# ============================================================================


def test_an_unset_model_path_says_how_to_pass_it(job, monkeypatch):
    monkeypatch.setattr(run_answer, "MODEL_PATH", run_answer.home(""))
    with pytest.raises(SystemExit, match="MODEL_PATH is not set"):
        run_answer.main()
    assert FakeLLM.loads == []


def test_a_missing_model_folder_is_named(job, monkeypatch):
    monkeypatch.setattr(run_answer, "MODEL_PATH", job.tmp / "models" / "Nope-7B")
    with pytest.raises(SystemExit, match="model folder not found: '.*Nope-7B'"):
        run_answer.main()


def test_a_missing_input_file_is_named(job, monkeypatch):
    monkeypatch.setattr(run_answer, "INPUT_FILE", job.tmp / "gone.json")
    with pytest.raises(SystemExit, match="input file not found: .*gone.json"):
        run_answer.main()
    assert FakeLLM.loads == []


def broken_question(**change):
    item = question("q0001")
    item.update(change)
    return item


@pytest.mark.parametrize("content, fault", [
    ("{not json", "is not a valid JSON file"),
    ('["a list"]', "expected a retrieval file"),
    ('{"collection": "x", "top_k": 5}', "the field 'questions' is missing"),
    ('{"top_k": 5, "questions": []}', "the field 'collection' is missing"),
    ('{"collection": "x", "top_k": 5, "questions": []}', "'questions' must be a list with at least one question"),
    (json.dumps({"collection": "x", "top_k": 5, "questions": ["text"]}), "question 1: expected an object"),
    (json.dumps({"collection": "x", "top_k": 5, "questions": [{"id": "q0009", "question": "?"}]}),
     "question q0009: the field 'company' is missing"),
    (json.dumps({"collection": "x", "top_k": 5, "questions": [question("q0001"), question("q0001")]}),
     "question q0001: this id appears twice"),
    (json.dumps({"collection": "x", "top_k": 5, "questions": [broken_question(retrieved=[])]}),
     "question q0001: 'retrieved' must be a list with at least one chunk"),
    (json.dumps({"collection": "x", "top_k": 5, "questions": [broken_question(retrieved=[{"rank": 1}])]}),
     "question q0001: a retrieved chunk has no 'chunk_id'"),
    (json.dumps({"collection": "x", "top_k": 5, "questions": [broken_question(retrieved=["c1"])]}),
     "question q0001: a retrieved chunk is not an object"),
])
def test_an_input_file_that_is_not_a_retrieval_file_is_named_with_its_fault(job, monkeypatch, content, fault):
    file = job.tmp / "bad.json"
    file.write_text(content, encoding="utf-8")
    monkeypatch.setattr(run_answer, "INPUT_FILE", file)
    with pytest.raises(SystemExit, match=fault):
        run_answer.main()
    assert FakeLLM.loads == []


def test_an_input_file_that_is_not_utf8_is_named(job, monkeypatch):
    file = job.tmp / "latin.json"
    file.write_bytes(b'{"collection": "caf\xe9"}')
    monkeypatch.setattr(run_answer, "INPUT_FILE", file)
    with pytest.raises(SystemExit, match="is not a valid JSON file"):
        run_answer.main()


@pytest.mark.parametrize("content", ["{half", '{"model": "x"}', '{"answers": [{"answer": "no id"}]}', '{"answers": 5}'])
def test_a_broken_partial_file_says_to_delete_it(job, content):
    job.folder.mkdir(parents=True)
    (job.folder / "plain_chunks_filtered_answers.partial.json").write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match="is broken .*Delete it to answer every question again"):
        run_answer.main()
    assert FakeLLM.loads == []


def test_a_model_path_that_is_a_file_is_refused(job, monkeypatch):
    file = job.tmp / "models" / "model.bin"
    file.write_bytes(b"x")
    monkeypatch.setattr(run_answer, "MODEL_PATH", file)
    with pytest.raises(SystemExit, match="model folder not found"):
        run_answer.main()


def test_home_expands_the_tilde():
    assert run_answer.home("~/answering") == Path.home() / "answering"


@pytest.mark.parametrize("change, fault", [
    ({"question": 42}, "question q0001: 'question' must be text"),
    ({"company": None}, "question q0001: 'company' must be text"),
])
def test_a_question_field_that_is_not_text_is_named(job, monkeypatch, change, fault):
    monkeypatch.setattr(run_answer, "INPUT_FILE", write_input(job.tmp, [broken_question(**change)]))
    with pytest.raises(SystemExit, match=fault):
        run_answer.main()
    assert FakeLLM.loads == []


@pytest.mark.parametrize("field, value", [("text", 5), ("path", ["Guide"]), ("doc_key", None), ("company", 1)])
def test_a_chunk_field_that_is_not_text_names_the_chunk(job, monkeypatch, field, value):
    item = question("q0001")
    item["retrieved"][1][field] = value
    monkeypatch.setattr(run_answer, "INPUT_FILE", write_input(job.tmp, [item]))
    with pytest.raises(SystemExit, match=f"question q0001: chunk q0001-c2: '{field}' must be text"):
        run_answer.main()
    assert FakeLLM.loads == []


# ============================================================================
# GROUP 5: problems while the job runs, and files that cannot be written
# ============================================================================


def test_a_results_folder_that_cannot_be_made_stops_before_the_model_loads(job, monkeypatch):
    blocker = job.tmp / "not_a_folder"
    blocker.write_text("x")
    monkeypatch.setattr(run_answer, "OUT_ROOT", blocker)
    with pytest.raises(SystemExit, match="cannot make the results folder"):
        run_answer.main()
    assert FakeLLM.loads == []


def test_a_results_folder_that_cannot_be_written_stops_before_the_model_loads(job, monkeypatch):
    monkeypatch.setattr(run_answer.os, "access", lambda path, mode: False)
    with pytest.raises(SystemExit, match="cannot write to the results folder .*Set OUT_ROOT"):
        run_answer.main()
    assert FakeLLM.loads == []


def test_a_partial_file_from_another_input_stops_before_the_model_loads(job):
    job.folder.mkdir(parents=True)
    (job.folder / "plain_chunks_filtered_answers.partial.json").write_text(
        json.dumps({"answers": [{"id": "q0001"}, {"id": "q0999"}]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="answers to 1 questions that are not in the input file .*first: q0999"):
        run_answer.main()
    assert FakeLLM.loads == []


def test_a_partial_file_that_answers_everything_is_finished_without_the_model(job):
    job.folder.mkdir(parents=True)
    done = [{"id": q, "answer": "a", "finish_reason": "stop"} for q in ("q0003", "q0001", "q0002")]
    (job.folder / "plain_chunks_filtered_answers.partial.json").write_text(json.dumps({"answers": done}))
    run_answer.main()
    assert FakeLLM.loads == []
    assert [a["id"] for a in answers_file(job)["answers"]] == ["q0001", "q0002", "q0003"]   # input order
    log, = run_log(job)
    assert log["answered_by_this_job"] == 0 and log["vllm"] is None


def test_too_few_replies_stop_the_job_and_keep_the_earlier_batches(job, monkeypatch):
    monkeypatch.setattr(run_answer, "BATCH_SIZE", 2)
    FakeLLM.drop_on_call = 2
    with pytest.raises(SystemExit, match="the model gave 0 replies for 1 questions"):
        run_answer.main()
    partial = json.loads((job.folder / "plain_chunks_filtered_answers.partial.json").read_text())
    assert [a["id"] for a in partial["answers"]] == ["q0001", "q0002"]
    assert not (job.folder / "plain_chunks_filtered_answers.json").exists()


def test_save_json_names_a_file_it_cannot_write(tmp_path):
    (tmp_path / "blocker").write_text("x")
    with pytest.raises(SystemExit, match="cannot write .*blocker.*out.json"):
        run_answer.save_json(tmp_path / "blocker" / "out.json", {"answers": []})


def test_a_full_disk_while_saving_is_named(job, monkeypatch):
    def full_disk(self, text, encoding):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(run_answer.Path, "write_text", full_disk)
    with pytest.raises(SystemExit, match="cannot write .*partial.json: .*No space left on device"):
        run_answer.main()


def test_a_run_log_that_cannot_be_written_is_named_after_the_answers_are_saved(job):
    job.folder.mkdir(parents=True)
    (job.folder / "run_log.jsonl").mkdir()                       # a folder where the log file should be
    with pytest.raises(SystemExit, match="the answers are saved, but the run log .* cannot be written"):
        run_answer.main()
    assert len(answers_file(job)["answers"]) == 3


# ============================================================================
# GROUP 6: the committed retrieval files are valid input
# ============================================================================


RETRIEVAL = Path(__file__).resolve().parents[2] / "output" / "retrieval"
TOP5_FILES = sorted(RETRIEVAL.glob("*/*_top5.json"))


@pytest.mark.skipif(not TOP5_FILES, reason="no retrieval files in output/retrieval")
@pytest.mark.parametrize("path", TOP5_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_committed_top5_file_is_a_valid_input(path):
    data = run_answer.read_input(path)
    assert len(data["questions"]) == 1071
    assert all(len(item["retrieved"]) == 5 for item in data["questions"])
