"""A small, made-up results dict that every page of the results site can be built from (tests only),
and a guard that keeps this machine's .env and judge settings out of the tests."""

import pytest

from src.app import settings
from src.app.published import MODEL_NAMES

MODELS = list(MODEL_NAMES.values())
CHUNKS = ["plain", "with path", "enriched"]
VERDICTS = ["complete", "partial", "missing"]
FORMATS = ["md", "docx", "pdf_pymupdf", "pdf_docling"]


def summary(score=90.0):
    """A group summary as experiments/answering/retrieval_vs_answer/results.json holds it."""
    return {"answers": 10, "questions": 5, "score": score, "low": score - 5, "high": score + 5,
            "shares": {"correct": 85.0, "partly": 10.0, "wrong": 5.0, "no_answer": 0.0}}


def gap(value, low, high):
    return {"gap": value, "low": low, "high": high, "pairs": 100}


def make_small_results():
    """The smallest results dict the pages can show."""
    score = {"score": 70.0, "low": 68.0, "high": 72.0}
    answers = {
        "overall": {m: score for m in MODELS},
        "head_to_head": [
            {"a": "Qwen3-8B", "b": "Qwen2.5-32B", "what": "8B vs older 32B", "gap": 5.1, "low": 4.0, "high": 6.3},
            {"a": "Qwen3-32B-FP8", "b": "Qwen3-32B", "what": "8-bit <weights>", "gap": 0.3, "low": -0.1, "high": 0.6},
        ],
        "model_x_chunks": {m: {"plain": 60.0, "with path": 85.0, "enriched": 86.0} for m in MODELS},
        "model_x_format": {m: {f: 77.0 for f in FORMATS} for m in MODELS},
        "judge_checks": {"repeats_same": [9, 10], "anchors_correct_kept": [19, 20], "anchors_other_kept": [3, 4]},
        "label_shares": {m: {"all": {"correct": 70.0, "partly": 10.0, "wrong": 5.0, "no_answer": 15.0}} for m in MODELS},
        "speed": {m: {"gen_seconds": 30.0 + i * 10, "load_seconds_median": 100.0, "new_tok_q": 60, "score": 70.0}
                  for i, m in enumerate(MODELS)},
        "answer_sets": [{}] * 84,
        "winners": {"overall": [{"n": 1071}], "by company": [{}] * 5},
    }
    chunk = {"verdicts": {v: dict(summary(), question_share=33.3) for v in VERDICTS},
             "models": {m: {"complete": 95.0, "partial": 70.0, "missing": 10.0} for m in MODELS}}
    joined = {
        "chunks": {c: chunk for c in CHUNKS},
        "complete_by_model": {m: summary(95.0) for m in MODELS},
        "model_by_verdict": {m: {"complete": 95.0, "partial": 70.0, "missing": 10.0} for m in MODELS},
        "complete_answers": 600, "all_answers": 1000,
        "same_chunk_gaps": [{"a": "Qwen3-8B", "b": "Qwen2.5-7B", "what": "newer generation", "all": gap(7.2, 5.8, 8.5),
                             "by_chunks": {c: gap(7.0, 5.0, 9.0) for c in CHUNKS}}],
        "complete_by_type": {"Temporal": summary(75.0)},
        "examples": [{"id": "q1", "title": "Reading <tables>", "note": "It took care.", "type": "Boolean",
                      "company": "Acme", "question": "Is it <blue>?",
                      "chunks": [{"path": "Acme > Colours", "text": "It is blue."}],
                      "answers": [{"model": "Qwen3-8B", "label": "wrong", "text": "No.\n\n(Sources: [1])"},
                                  {"model": "Qwen3-32B", "label": "correct", "text": "Yes."}]}],
    }
    gaps = {
        "path_vs_plain": gap(25.7, 23.5, 28.0), "enriched_vs_path": gap(0.3, -1.0, 1.6),
        "formats_vs_md": {"docx": gap(0.5, 0.2, 0.8), "pdf_pymupdf": gap(-3.1, -3.9, -2.3),
                          "pdf_docling": gap(-1.1, -1.8, -0.5)},
        "largest": [dict(gap(26.0, 23.8, 28.3), choice="Chunk type", a="enriched", b="plain"),
                    dict(gap(8.3, 7.2, 9.4), choice="Model", a="Qwen3-32B-FP8", b="Qwen2.5-7B"),
                    dict(gap(3.6, 2.8, 4.3), choice="Document format", a="docx", b="pdf_pymupdf")],
    }
    return {
        "answers": answers,
        "retrieval": {"k": 5, "questions": 100, "table": {
            "ours, <plain>": {"recall": 0.5, "precision": 0.1, "mrr": 0.4, "ndcg": 0.45, "useful": 60},
            "ours, with path": {"recall": 0.88, "precision": 0.27, "mrr": 0.81, "ndcg": 0.85, "useful": 95},
            "authors, normal chunks": {"recall": 0.88, "precision": 0.26, "mrr": 0.81, "ndcg": 0.85, "useful": 96}}},
        "completeness": [{"source": "md", "chunks": c, "n": 2, "complete": 50.0, "partial": 0.0, "missing": 50.0}
                         for c in CHUNKS],
        "enrichment": {"Model A": {"final_score": 90.0, "reading_score": 88.0, "rules_score": 95.0},
                       "Model B": {"final_score": 80.0, "reading_score": 78.0, "rules_score": 85.0}},
        "joined": joined,
        "gaps": gaps,
    }


@pytest.fixture
def small_results():
    """A fresh copy of the small results for each test."""
    return make_small_results()


@pytest.fixture(autouse=True)
def no_settings_from_this_machine(tmp_path, monkeypatch):
    """Keep a real .env and the shell's judge settings out of every test, and undo what a test sets."""
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "no_such.env")
    for name in settings.KEYS:
        monkeypatch.setenv(name, "")                     # recorded first, so the end of the test restores it
        monkeypatch.delenv(name)
