"""Layer 1 of the evaluation: check each model's enrichment against the fixed rules.

Run it from the project folder:  python3 experiments/enrichment/evaluation/score_rules.py

The rules are written in README.md, in this same folder. Keep the two in step.

Run it only AFTER the reading is done. Its output names the models, so seeing it first
would spoil the blind reading.

It writes two files next to this script:
  - rules_scores.json   : every rule's pass rate per model, the field scores and the rule score
  - rules_failures.json : every check that failed (model, rule, chunk id, what failed), to look at by hand
"""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # the project folder
ENRICH = ROOT / "experiments" / "enrichment"
SAMPLE_FILE = ENRICH / "sample50.json"
CHUNKS_DIR = ROOT / "output" / "chunks"
OUT_DIR = Path(__file__).resolve().parent

MODELS = ["Qwen2.5-7B-Instruct", "Qwen2.5-32B-Instruct", "Qwen3-32B", "Mistral-Small-3.2-24B-Instruct-2506"]

# The folder each kind of result is in.
SUMMARY_QUESTIONS = "summary_and_questions_enrichment"
KEYWORDS = "keyword_enrichment"
RELATED_WORDS = "related_words_enrichment"

# ---- the fixed numbers of the rules (see README.md) --------------------------------------

SUMMARY_MAX_WORDS = 40      # S2: a summary has 1 to this many words
MIN_CHUNK_WORDS = 20        # S4, K4, R6: only checked for chunks of at least this many words
REPEAT_OVERLAP = 0.8        # Q4: two questions sharing this share of their words are a repeat
ON_CHUNK_SHARE = 0.5        # Q5: at least this share of a question's content words must be in the chunk
KEYWORD_MAX_WORDS = 4       # K3: a keyword has 1 to this many words
RELATED_MAX_WORDS = 3       # R3: a related word has 1 to this many words
BROAD_CHUNKS = 5            # R4: a related word found in this many chunks' lists (or more) is too broad

# S3: a summary must not start with these.
OPENERS = [
    "the chunk", "this chunk", "the text", "this text", "the section",
    "this section", "the document", "this document", "the passage", "this passage",
]

# Q3: a question must not contain these.
BANNED = [
    "this section", "the chunk", "this chunk", "the document", "this document",
    "the text", "this text", "the above", "the passage", "this passage",
]

# Q5: question words and fillers. They are not "content words", so they are not looked for in the chunk.
# (Words shorter than 4 letters are left out anyway.)
FILLERS = set(
    "what which where when whom whose does were could should would will from with about "
    "this that these those there their they them been being have into than then also".split()
)

# Which rules belong to which field. A field's score is the average of its rules.
FIELDS = {
    "summary": ["S1", "S2", "S3", "S4", "S5"],
    "questions": ["Q1", "Q2", "Q3", "Q4", "Q5"],
    "keywords": ["K1", "K2", "K3", "K4"],
    "related_words": ["R1", "R2", "R3", "R4", "R5", "R6"],
}


# ---- small helpers ------------------------------------------------------------------------

def words(text):
    """The words of a text in lower case: runs of letters and digits only."""
    return re.findall(r"[a-z0-9]+", text.lower())


def numbers(text):
    """The numbers in a text, with thousands commas removed: '1,200' becomes '1200'."""
    return {n.replace(",", "").rstrip(",") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def has_phrase(text, phrase):
    """True if the phrase is in the text as whole words, ignoring capital letters."""
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text.lower()) is not None


def normal(text):
    """Lower case, one space between words. Used to count the same related word across chunks."""
    return " ".join(text.lower().split())


def load_results(folder, model):
    """All results of one model in one folder, as {chunk id: result}. Empty if there are none yet."""
    results = {}
    for result_file in (ENRICH / folder / model).glob("*/md/*.json"):
        for result in json.loads(result_file.read_text(encoding="utf-8")):
            results[result["id"]] = result
    return results


def think_tags(folder, model):
    """How many replies had thinking tags, from the run's run_info.json (None if there is no run yet)."""
    info_file = ENRICH / folder / model / "run_info.json"
    if not info_file.exists():
        return None
    return json.loads(info_file.read_text(encoding="utf-8")).get("think_tags")


class Tally:
    """Counts, for every rule, how many checks passed and how many were made, and keeps the failures."""

    def __init__(self, model):
        self.model = model
        self.counts = {}       # rule -> [passed, checked]
        self.failures = []     # one entry for every check that failed

    def check(self, rule, passed, chunk_id, what):
        counts = self.counts.setdefault(rule, [0, 0])
        counts[0] += 1 if passed else 0
        counts[1] += 1
        if not passed:
            self.failures.append({"model": self.model, "rule": rule, "chunk": chunk_id, "what": what})


# ---- the rules, one field at a time ----------------------------------------------------------

def check_summary_and_questions(tally, chunk, result):
    """S1 to S5 and Q1 to Q5 for one chunk."""
    cid = chunk["id"]
    context = chunk["text"] + "\n" + chunk["path"]   # the chunk text and its section path
    chunk_words = len(chunk["text"].split())

    valid = (
        result is not None
        and "error" not in result
        and isinstance(result.get("summary"), str)
        and isinstance(result.get("questions"), list)
    )
    what = "missing" if result is None else "bad reply"
    tally.check("S1", valid, cid, what)
    tally.check("Q1", valid, cid, what)
    if not valid:
        return                       # a bad reply is punished once, here, and not checked further

    summary = result["summary"]
    summary_words = len(summary.split())
    tally.check("S2", 1 <= summary_words <= SUMMARY_MAX_WORDS, cid, f"{summary_words} words")
    tally.check("S3", not any(summary.lower().lstrip(" \"'").startswith(o) for o in OPENERS), cid, summary)
    if chunk_words >= MIN_CHUNK_WORDS:
        tally.check("S4", summary_words < chunk_words, cid, f"summary {summary_words} words, chunk {chunk_words}")
    invented = numbers(summary) - numbers(context)
    tally.check("S5", not invented, cid, f"numbers not in the chunk: {sorted(invented)}")

    questions = result["questions"]
    context_words = set(words(context))
    for question in questions:
        tally.check("Q2", question.strip().endswith("?"), cid, question)
        tally.check("Q3", not any(has_phrase(question, b) for b in BANNED), cid, question)
        content = [w for w in words(question) if len(w) >= 4 and not w.isdigit() and w not in FILLERS]
        share = sum(w in context_words for w in content) / len(content) if content else 1.0
        tally.check("Q5", share >= ON_CHUNK_SHARE, cid, f"{share:.2f} of content words in the chunk: {question}")
    if len(questions) >= 2:          # with fewer than two questions there is nothing to repeat
        sets = [set(words(q)) for q in questions]
        repeat = any(
            len(a & b) / max(1, len(a | b)) >= REPEAT_OVERLAP
            for i, a in enumerate(sets)
            for b in sets[i + 1 :]
        )
        tally.check("Q4", not repeat, cid, " | ".join(questions))


def check_keywords(tally, chunk, result):
    """K1 to K4 for one chunk."""
    cid = chunk["id"]
    valid = result is not None and "error" not in result and isinstance(result.get("keywords"), list)
    tally.check("K1", valid, cid, "missing" if result is None else "bad reply")
    if not valid:
        return

    kept, dropped = result["keywords"], result.get("dropped_keywords", [])
    for keyword in kept:
        tally.check("K2", True, cid, keyword)
    for keyword in dropped:
        tally.check("K2", False, cid, f"not in the chunk: {keyword}")
    for keyword in kept:
        tally.check("K3", 1 <= len(keyword.split()) <= KEYWORD_MAX_WORDS, cid, keyword)
    if len(chunk["text"].split()) >= MIN_CHUNK_WORDS:
        tally.check("K4", len(kept) >= 1, cid, "no keywords")


def check_related_words(tally, chunk, result, chunks_per_word):
    """R1 to R6 for one chunk. chunks_per_word says in how many chunks' lists each word appears."""
    cid = chunk["id"]
    context = chunk["text"] + "\n" + chunk["path"]
    valid = result is not None and "error" not in result and isinstance(result.get("related_words"), list)
    tally.check("R1", valid, cid, "missing" if result is None else "bad reply")
    if not valid:
        return

    kept, dropped = result["related_words"], result.get("dropped_related_words", [])
    for word in kept:
        tally.check("R2", True, cid, word)
    for word in dropped:
        tally.check("R2", False, cid, f"already in the chunk: {word}")
    for word in kept:
        tally.check("R3", 1 <= len(word.split()) <= RELATED_MAX_WORDS, cid, word)
        tally.check("R4", chunks_per_word[normal(word)] < BROAD_CHUNKS, cid,
                    f"{word} (in {chunks_per_word[normal(word)]} chunks)")
        invented = numbers(word) - numbers(context)
        tally.check("R5", not invented, cid, f"{word}: numbers not in the chunk: {sorted(invented)}")
    if len(chunk["text"].split()) >= MIN_CHUNK_WORDS:
        tally.check("R6", len(kept) >= 1, cid, "no related words")


# ---- one model ----------------------------------------------------------------------------------

def score_model(model, sample_chunks):
    """All the rules for one model. Returns its scores and its failures."""
    tally = Tally(model)
    summary_questions = load_results(SUMMARY_QUESTIONS, model)
    keywords = load_results(KEYWORDS, model)
    related_words = load_results(RELATED_WORDS, model)

    # R4 needs to know, for each related word, in how many chunks' lists it appears.
    chunks_per_word = Counter()
    for result in related_words.values():
        for word in {normal(w) for w in result.get("related_words", [])}:
            chunks_per_word[word] += 1

    for chunk in sample_chunks:
        if summary_questions:
            check_summary_and_questions(tally, chunk, summary_questions.get(chunk["id"]))
        if keywords:
            check_keywords(tally, chunk, keywords.get(chunk["id"]))
        if related_words:
            check_related_words(tally, chunk, related_words.get(chunk["id"]), chunks_per_word)

    # Pass rate of every rule that was checked at least once.
    rules = {
        rule: {"passed": passed, "checked": checked, "rate": round(100 * passed / checked, 1)}
        for rule, (passed, checked) in sorted(tally.counts.items())
    }

    # A field's score: the average of its rules. None if the field has no results yet.
    has_results = {
        "summary": bool(summary_questions),
        "questions": bool(summary_questions),
        "keywords": bool(keywords),
        "related_words": bool(related_words),
    }
    fields = {}
    for field, field_rules in FIELDS.items():
        rates = [rules[r]["rate"] for r in field_rules if r in rules]
        fields[field] = round(sum(rates) / len(rates), 1) if has_results[field] and rates else None

    complete = all(score is not None for score in fields.values())
    gate = {
        "summary_questions": think_tags(SUMMARY_QUESTIONS, model),
        "keywords": think_tags(KEYWORDS, model),
        "related_words": think_tags(RELATED_WORDS, model),
    }
    return {
        "rules": rules,
        "fields": fields,
        "rules_score": round(sum(fields.values()) / len(fields), 1) if complete else None,
        "complete": complete,
        "think_tags": gate,
        "thinking_off": not any(tags for tags in gate.values() if tags),
    }, tally.failures


# ---- all models -------------------------------------------------------------------------------

def main():
    sample = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))["chunks"]
    sample_chunks = []
    for item in sample:
        for chunk in json.loads((CHUNKS_DIR / item["file"]).read_text(encoding="utf-8")):
            if chunk["id"] == item["id"]:
                sample_chunks.append(chunk)

    scores, failures = {}, []
    for model in MODELS:
        scores[model], model_failures = score_model(model, sample_chunks)
        failures += model_failures

    (OUT_DIR / "rules_scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "rules_failures.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")

    show = lambda value: "  -  " if value is None else f"{value:5.1f}"
    print(f"{'model':38} summary questions keywords related  RULES  thinking off")
    for model, s in scores.items():
        f = s["fields"]
        print(
            f"{model:38} {show(f['summary'])}   {show(f['questions'])}     {show(f['keywords'])}    "
            f"{show(f['related_words'])}  {show(s['rules_score'])}  {s['thinking_off']}"
        )
    if not all(s["complete"] for s in scores.values()):
        print("Some fields have no results yet, so their RULES score is left empty.")
    print(f"wrote rules_scores.json and rules_failures.json ({len(failures)} failed checks)")


if __name__ == "__main__":
    main()
