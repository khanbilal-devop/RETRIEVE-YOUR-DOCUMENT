"""Check the committed answers (output/answers/) against the committed retrieval files.

84 answer sets: 4 sources x 7 models x 3 chunk types. Each must answer all 1,071 questions, in the
order of its retrieval file, using exactly the chunks that file gave. The tests skip when the
folders are not there.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ANSWERS = ROOT / "output" / "answers"
RETRIEVAL = ROOT / "output" / "retrieval"
SOURCE_FOLDER = {"md": "md", "docx": "docx", "pdf_pymupdf": "pymupdf", "pdf_docling": "docling"}
ANSWER_FILES = sorted(ANSWERS.glob("*/*/*_answers.json"))

pytestmark = pytest.mark.skipif(not ANSWER_FILES, reason="no answers in output/answers")


def retrieval_for(answer_file):
    """The retrieval file an answer set was made from: plain, with path or enriched (reranked)."""
    collection = json.loads(answer_file.read_text(encoding="utf-8"))["collection"]
    if collection.startswith("enriched"):
        kind = "enriched_chunks_reranked"
    elif collection.startswith("plain"):
        kind = "plain_chunks"
    else:
        kind = "chunks_with_path"
    folder = SOURCE_FOLDER[answer_file.parts[-3]]
    return RETRIEVAL / folder / (kind + "_top5.json")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_there_are_84_answer_sets_7_models_per_source_and_3_per_model():
    assert len(ANSWER_FILES) == 84
    for source in SOURCE_FOLDER:
        models = [p for p in (ANSWERS / source).iterdir() if p.is_dir()]
        assert len(models) == 7
        assert all(len(list(m.glob("*_answers.json"))) == 3 for m in models)


@pytest.mark.parametrize("path", ANSWER_FILES, ids=lambda p: "/".join(p.parts[-3:]))
def test_each_set_answers_every_question_with_the_chunks_retrieval_gave(path):
    data = load(path)
    retrieval = load(retrieval_for(path))
    assert data["model"] == path.parent.name
    assert data["top_k"] == 5
    assert path.name == data["collection"] + "_answers.json"
    assert [a["id"] for a in data["answers"]] == [q["id"] for q in retrieval["questions"]]
    chunks = {q["id"]: [c["chunk_id"] for c in q["retrieved"]] for q in retrieval["questions"]}
    for answer in data["answers"]:
        assert answer["retrieved_chunk_ids"] == chunks[answer["id"]], answer["id"]
        assert answer["finish_reason"] in ("stop", "length"), answer["id"]
        assert isinstance(answer["answer"], str) and answer["answer"].strip(), answer["id"]


@pytest.mark.parametrize("folder", sorted({p.parent for p in ANSWER_FILES}), ids=lambda p: "/".join(p.parts[-2:]))
def test_each_model_folder_has_a_run_log_and_no_leftover_partial_files(folder):
    assert (folder / "run_log.jsonl").is_file()
    assert not list(folder.glob("*.partial.json")) and not list(folder.glob("*.tmp"))


def test_few_answers_hit_the_token_cap():
    cut_off = sum(a["finish_reason"] == "length" for p in ANSWER_FILES for a in load(p)["answers"])
    assert cut_off == 133                                         # 0.15% of 89,964, see docs/answering.md
