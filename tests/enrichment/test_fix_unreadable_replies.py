"""Tests for src/enrichment/fix_unreadable_replies.py, which fixes the last unreadable replies
using only the model's own words.

Each test builds a small enriched chunk with a failure, like the ones the real run left, in a
temporary folder. No model is needed.
"""

import json

from src.enrichment import fix_unreadable_replies as fix

# A summary reply without quote marks around the summary and without the comma after it.
BROKEN_SUMMARY = '{\n  "summary": Boot space of the Aventro.\n  "questions": ["How big is the Aventro boot?"]\n}'

# A related-words reply with a first try, then a corrected one.
TWO_TRIES = '{"related_words": ["trunk", "boot"]} Sorry, again: {"related_words": ["trunk", "luggage space"]}'


def failed_record(kind, reply):
    """An enriched chunk whose `kind` part failed, as run_full.py saves it."""
    missing = {"summary and questions": "summary and questions: bad reply",
               "related words": "related words: bad reply"}[kind]
    return {
        "id": "x", "text": "The boot holds 400 litres.", "path": "Aventro > Cargo",
        "enrichment": {"summary": None, "questions": None, "keywords": ["boot"], "related_words": None,
                       "dropped_keywords": [], "dropped_related_words": None},
        "missing": [missing],
        "failures": {kind: {"reason": "invalid JSON", "raw_reply": reply}},
    }


# ============================================================================
# GROUP 1: the two fixers
# ============================================================================


def test_fix_summary_puts_the_quote_marks_and_comma_back():
    assert fix.fix_summary(BROKEN_SUMMARY) == {"summary": "Boot space of the Aventro.",
                                               "questions": ["How big is the Aventro boot?"]}


def test_fix_summary_leaves_a_quoted_summary_alone():
    # The summary already has quote marks, so this is a different fault: do not guess.
    assert fix.fix_summary('{"summary": "S."\n "questions": []}') is None


def test_fix_summary_gives_none_when_there_is_no_summary():
    assert fix.fix_summary("no json at all") is None


def test_last_related_words_takes_the_last_good_object():
    assert fix.last_related_words(TWO_TRIES) == ["trunk", "luggage space"]


def test_last_related_words_skips_a_broken_start():
    assert fix.last_related_words('{"related_words": ["tru {"related_words": ["trunk"]}') == ["trunk"]


def test_last_related_words_gives_none_when_nothing_reads():
    assert fix.last_related_words('{"related_words": [') is None


# ============================================================================
# GROUP 2: fixing one record
# ============================================================================


def test_a_fixed_summary_fills_the_fields_and_leaves_a_repaired_note():
    record = failed_record("summary and questions", BROKEN_SUMMARY)
    assert fix.fix_record(record) == ["summary and questions"]
    assert record["enrichment"]["summary"] == "Boot space of the Aventro."
    assert record["missing"] == [] and "failures" not in record
    note = record["repaired"]["summary and questions"]
    assert note["first_raw_reply"] == BROKEN_SUMMARY and note["first_failure"] == "invalid JSON"


def test_fixed_related_words_still_go_through_the_check():
    # "boot" is in the chunk, so the usual check drops it.
    record = failed_record("related words", '{"related_words": ["trunk", "boot"]}')
    assert fix.fix_record(record) == ["related words"]
    assert record["enrichment"]["related_words"] == ["trunk"]
    assert record["enrichment"]["dropped_related_words"] == ["boot"]
    assert record["missing"] == []


def test_a_reply_that_cannot_be_fixed_stays_a_failure():
    record = failed_record("related words", "nothing usable")
    assert fix.fix_record(record) == []
    assert record["missing"] == ["related words: bad reply"]
    assert "related words" in record["failures"] and "repaired" not in record


def test_a_record_without_failures_is_untouched():
    record = {"id": "x", "text": "t", "path": "p", "enrichment": {}, "missing": []}
    assert fix.fix_record(record) == [] and record == {"id": "x", "text": "t", "path": "p", "enrichment": {}, "missing": []}


# ============================================================================
# GROUP 3: the whole folder and main()
# ============================================================================


def test_fix_folder_writes_a_fixed_copy_and_keeps_the_original(tmp_path):
    src, out = tmp_path / "results", tmp_path / "fixed"
    file = src / "Acme" / "docx" / "guide.json"
    file.parent.mkdir(parents=True)
    records = [failed_record("summary and questions", BROKEN_SUMMARY), failed_record("related words", "nothing")]
    file.write_text(json.dumps(records), encoding="utf-8")

    assert fix.fix_folder(src, out) == 1
    fixed = json.loads((out / "Acme" / "docx" / "guide.json").read_text(encoding="utf-8"))
    assert fixed[0]["missing"] == [] and fixed[1]["missing"] == ["related words: bad reply"]
    assert json.loads(file.read_text(encoding="utf-8")) == records          # the original is not changed


def test_main_without_two_folders_prints_usage_and_returns_2(capsys):
    assert fix.main([]) == 2
    assert "usage:" in capsys.readouterr().err


def test_main_fixes_and_reports(tmp_path, capsys):
    src = tmp_path / "results"
    (src / "Acme" / "md").mkdir(parents=True)
    (src / "Acme" / "md" / "guide.json").write_text(json.dumps([failed_record("related words", TWO_TRIES)]), encoding="utf-8")
    assert fix.main([str(src), str(tmp_path / "fixed")]) == 0
    printed = capsys.readouterr().out
    assert "fixed 1 replies" in printed and "chunks still missing something: 0" in printed
