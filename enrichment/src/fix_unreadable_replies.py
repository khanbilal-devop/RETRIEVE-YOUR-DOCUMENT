"""Fix enriched chunks whose reply could not be read, using only the model's own words.

Run from the project root, on a copy of the results (the repair job on the cluster has already run):
    .venv/bin/python -m enrichment.src.fix_unreadable_replies <results folder> <where the fixed copy goes>
It was used on the 10 chunks of the DOCX and PDF results that repair mode could not fix.

summary and questions: the model wrote  "summary": Some text.  without quote marks and without the
  comma after it. We put the quote marks and the comma back, then read the reply with the same
  reader as every other chunk.
related words: the model wrote its list twice (a first try, then a corrected one) or garbled the
  start. We take the LAST complete JSON object in the reply, then apply the usual check.
A fixed chunk gets a "repaired" note with the reason, the raw reply and what was done.
"""
import importlib.util, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "experiments" / "enrichment"   # the tested scripts
SRC = Path(sys.argv[1])      # the downloaded results
OUT = Path(sys.argv[2])      # where the fixed copy goes


def load(folder, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / folder / name)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

summary_mod = load("summary_and_questions_enrichment", "summary_questions.py")
related_mod = load("related_words_enrichment", "related_words.py")


def fix_summary(reply):
    """Put the quote marks and the comma back around the summary text."""
    found = re.search(r'"summary":\s*(.+?)\n\s*"questions"', reply, re.S)
    if not found or found.group(1).lstrip().startswith('"'):
        return None
    fixed = reply[:found.start(1)] + json.dumps(found.group(1).strip(), ensure_ascii=False) + "," + reply[found.end(1):]
    result = summary_mod.read_reply(fixed)
    return None if "error" in result else result


def last_related_words(reply):
    """The related_words list of the last JSON object in the reply that reads fine."""
    decoder, words = json.JSONDecoder(), None
    for match in re.finditer(r"\{", reply):
        try:
            data, _ = decoder.raw_decode(reply[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("related_words"), list):
            words = [w for w in data["related_words"] if isinstance(w, str)]
    return words


fixed_count = 0
for file in sorted(SRC.rglob("*.json")):
    records = json.loads(file.read_text(encoding="utf-8"))
    changed = False
    for position, record in enumerate(records, start=1):
        for kind, failure in list(record.get("failures", {}).items()):
            reply, note = failure["raw_reply"], None
            if kind == "summary and questions":
                result = fix_summary(reply)
                if result:
                    record["enrichment"]["summary"], record["enrichment"]["questions"] = result["summary"], result["questions"]
                    record["missing"].remove("summary and questions: bad reply")
                    note = "put the quote marks and the comma back in the model's own reply"
            elif kind == "related words":
                words = last_related_words(reply)
                if words:
                    record["enrichment"]["related_words"], record["enrichment"]["dropped_related_words"] = related_mod.check_related_words(words, record)
                    record["missing"].remove("related words: bad reply")
                    note = "took the last complete JSON object of the model's own reply"
            if note:
                del record["failures"][kind]
                record.setdefault("repaired", {})[kind] = {"first_failure": failure["reason"], "first_raw_reply": reply, "fixed_by": note}
                changed, fixed_count = True, fixed_count + 1
                print(f"FIXED {file.relative_to(SRC)} chunk {position} [{kind}]")
                e = record["enrichment"]
                print("   ", (e["summary"] if kind.startswith("summary") else e["related_words"]))
        if not record.get("failures"):
            record.pop("failures", None)
    out = OUT / file.relative_to(SRC)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("fixed", fixed_count, "of 10")
left = sum(len(r.get("missing", [])) for f in OUT.rglob("*.json") for r in json.loads(f.read_text()))
print("chunks still missing something:", left)
