"""Tests for the three step scripts in src/enrichment/steps/ (summary and questions, keywords, related words).

They test what each script adds besides its prompt: the user message, the reader of the model's reply,
and the checks that keep or drop keywords and related words. The scripts are loaded the same way
run_full.py loads them, so the tests use exactly the code of the real run. No model is needed.
"""

import pytest

from src.enrichment import run_full

summary = run_full.load_script("summary")
keywords = run_full.load_script("keywords")
related = run_full.load_script("related")


def chunk(text, path="Aventro > Cargo"):
    return {"id": "x", "text": text, "path": path}


# ============================================================================
# GROUP 1: the prompts and the user messages
# ============================================================================


def test_every_prompt_asks_for_json_only():
    for module in (summary, keywords, related):
        assert "Reply with only a JSON object" in module.SYSTEM


def test_the_summary_message_puts_the_document_before_the_chunk():
    # The document first, so vLLM can reuse its work for every chunk of the same document.
    message = summary.make_user_message("THE DOCUMENT", chunk("The boot holds 400 litres."))
    assert message.index("THE DOCUMENT") < message.index("----------") < message.index("Aventro > Cargo")
    assert message.endswith("The boot holds 400 litres.")


def test_the_keyword_and_related_messages_have_only_the_path_and_the_chunk():
    for module in (keywords, related):
        message = module.make_user_message(chunk("The boot holds 400 litres."))
        assert message == "Section path: Aventro > Cargo\n\nThe chunk:\nThe boot holds 400 litres."


def test_clean_makes_file_names_comparable():
    assert summary.clean("Owner–Guide  2024") == summary.clean("owner-guide 2024") == "owner-guide 2024"


# ============================================================================
# GROUP 2: reading the summary-and-questions reply
# ============================================================================


def test_a_good_summary_reply_is_read():
    reply = '{"summary": " Boot space of the Aventro. ", "questions": ["How big is the boot?"]}'
    assert summary.read_reply(reply) == {"summary": "Boot space of the Aventro.", "questions": ["How big is the boot?"]}


def test_a_reply_in_a_code_fence_is_read():
    reply = '```json\n{"summary": "S.", "questions": []}\n```'
    assert summary.read_reply(reply) == {"summary": "S.", "questions": []}


def test_more_than_five_questions_are_cut_to_five_and_non_text_is_dropped():
    reply = '{"summary": "S.", "questions": ["a", 1, "b", "c", "d", "e", "f"]}'
    assert summary.read_reply(reply)["questions"] == ["a", "b", "c", "d", "e"]


@pytest.mark.parametrize("reply", [
    "",                                                    # nothing at all
    "I cannot help with that.",                            # no JSON
    '{"summary": "S."}',                                   # no questions key
    '{"summary": ["S."], "questions": []}',                # summary is not text
    '{"summary": "S.", "questions": "Q?"}',                # questions is not a list
    '{"summary": Boot space.\n "questions": []}',          # broken JSON (no quote marks)
])
def test_a_bad_summary_reply_is_kept_with_an_error(reply):
    assert summary.read_reply(reply) == {"error": "bad reply", "raw_reply": reply}


# ============================================================================
# GROUP 3: reading the keyword and related-word replies
# ============================================================================


def test_a_good_keyword_reply_is_read_and_blank_items_are_dropped():
    assert keywords.read_reply('{"keywords": [" boot ", "", 7, "400 litres"]}') == ["boot", "400 litres"]


def test_a_good_related_reply_is_read():
    assert related.read_reply('```\n{"related_words": ["trunk", "cargo space"]}\n```') == ["trunk", "cargo space"]


@pytest.mark.parametrize("reply", ["", "no json", '{"words": []}', '{"keywords": "boot"}', '{"keywords": [}'])
def test_a_bad_keyword_reply_gives_none(reply):
    assert keywords.read_reply(reply) is None


@pytest.mark.parametrize("reply", ["", "no json", '{"keywords": []}', '{"related_words": "trunk"}'])
def test_a_bad_related_reply_gives_none(reply):
    assert related.read_reply(reply) is None


def test_an_empty_list_is_a_valid_answer_not_a_failure():
    assert keywords.read_reply('{"keywords": []}') == []
    assert related.read_reply('{"related_words": []}') == []


# ============================================================================
# GROUP 4: whole-word matching
# ============================================================================


@pytest.mark.parametrize("word, text, expected", [
    ("boot", "The Boot holds 400 litres.", True),          # capitals do not matter
    ("fuel type", "Fuel   Type: petrol", True),            # extra spaces do not matter
    ("car", "Replace the cartridge.", False),              # not inside a longer word
    ("400", "It holds 1400 litres.", False),               # numbers too
    ("C++", "Written in C++ code.", True),                 # special characters are taken literally
    ("e-mail", "Send an e-mail.", True),
])
def test_appears_in_matches_whole_words_only(word, text, expected):
    assert keywords.appears_in(word, text) is expected
    assert related.appears_in(word, text) is expected


# ============================================================================
# GROUP 5: the keyword and related-word checks (the rules of section 2)
# ============================================================================


def test_a_keyword_not_in_the_chunk_is_dropped():
    kept, dropped = keywords.check_keywords(["boot", "trunk"], chunk("The boot holds 400 litres."))
    assert kept == ["boot"] and dropped == ["trunk"]


def test_a_keyword_may_come_from_the_path():
    kept, dropped = keywords.check_keywords(["Cargo"], chunk("It holds 400 litres."))
    assert kept == ["Cargo"] and dropped == []


def test_a_repeated_keyword_is_kept_once():
    kept, dropped = keywords.check_keywords(["boot", "Boot", "BOOT"], chunk("The boot."))
    assert kept == ["boot"] and dropped == []


def test_at_most_eight_keywords_are_kept():
    text = " ".join(f"word{n}" for n in range(12))
    kept, _ = keywords.check_keywords([f"word{n}" for n in range(12)], chunk(text))
    assert kept == [f"word{n}" for n in range(8)]


def test_a_related_word_already_in_the_chunk_is_dropped():
    kept, dropped = related.check_related_words(["trunk", "boot"], chunk("The boot holds 400 litres."))
    assert kept == ["trunk"] and dropped == ["boot"]


def test_a_related_word_in_the_path_is_dropped_too():
    kept, dropped = related.check_related_words(["cargo", "luggage space"], chunk("It holds 400 litres."))
    assert kept == ["luggage space"] and dropped == ["cargo"]


def test_a_related_word_inside_a_longer_word_is_kept():
    # "car" is not in "cartridge", so it is a new word for search.
    kept, dropped = related.check_related_words(["car"], chunk("Replace the cartridge."))
    assert kept == ["car"] and dropped == []


def test_at_most_eight_related_words_are_kept_and_repeats_are_skipped():
    words = ["trunk", "Trunk"] + [f"alt{n}" for n in range(10)]
    kept, dropped = related.check_related_words(words, chunk("The boot."))
    assert kept == ["trunk"] + [f"alt{n}" for n in range(7)] and dropped == []
