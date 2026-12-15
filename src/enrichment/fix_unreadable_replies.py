"""Fix enriched chunks whose reply could not be read, using only the model's own words.

Run from the project root, on a copy of the results (the repair job on the cluster has already run):
    .venv/bin/python -m src.enrichment.fix_unreadable_replies <results folder> <where the fixed copy goes>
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

STEPS = Path(__file__).resolve().parent / "steps"   # the tested scripts


def load(name):
    spec = importlib.util.spec_from_file_location(name, STEPS / name)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

summary_mod = load("summary_questions.py")
related_mod = load("related_words.py")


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


def drop_missing(record, text):
    """Take `text` out of the record's "missing" list, if it is there."""
    record["missing"] = [m for m in record.get("missing", []) if m != text]


def read_records(file, src):
    """Read one result file. Raises ValueError with the file name if it is not a list of enriched chunks."""
    name = file.relative_to(src).as_posix()
    try:
        records = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{name}: not valid JSON ({error.msg} at line {error.lineno})")
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError(f"{name}: expected a list of enriched chunks")
    for number, record in enumerate(records, start=1):
        if record.get("failures") and not isinstance(record.get("enrichment"), dict):
            raise ValueError(f"{name}, chunk {number}: has failures but no 'enrichment' block")
    return records


def fix_record(record):
    """Fix the failures of one enriched chunk in place. Returns the kinds it fixed, for example ["related words"]."""
    fixed = []
    for kind, failure in list(record.get("failures", {}).items()):
        reply, note = failure.get("raw_reply") if isinstance(failure, dict) else None, None
        if not isinstance(reply, str):
            continue                       # no reply text kept: nothing to fix from, leave the failure as it is
        if kind == "summary and questions":
            result = fix_summary(reply)
            if result:
                record["enrichment"]["summary"], record["enrichment"]["questions"] = result["summary"], result["questions"]
                drop_missing(record, "summary and questions: bad reply")
                note = "put the quote marks and the comma back in the model's own reply"
        elif kind == "related words":
            words = last_related_words(reply)
            if words:
                record["enrichment"]["related_words"], record["enrichment"]["dropped_related_words"] = related_mod.check_related_words(words, record)
                drop_missing(record, "related words: bad reply")
                note = "took the last complete JSON object of the model's own reply"
        if note:
            # The failure is gone; keep what happened under "repaired".
            del record["failures"][kind]
            record.setdefault("repaired", {})[kind] = {"first_failure": failure.get("reason"), "first_raw_reply": reply, "fixed_by": note}
            fixed.append(kind)
    if not record.get("failures"):
        record.pop("failures", None)       # no failure left: drop the empty block
    return fixed


def fix_folder(src, out):
    """Fix every result file under `src` and write the whole set, fixed or not, under `out`. Returns how many replies were fixed."""
    # Read every file first, so a broken file stops the run before anything is written.
    loaded = [(file, read_records(file, src)) for file in sorted(src.rglob("*.json"))]
    fixed_count = 0
    for file, records in loaded:
        for position, record in enumerate(records, start=1):
            for kind in fix_record(record):
                fixed_count += 1
                print(f"FIXED {file.relative_to(src)} chunk {position} [{kind}]")
                e = record["enrichment"]
                print("   ", (e["summary"] if kind.startswith("summary") else e["related_words"]))
        target = out / file.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return fixed_count


def main(args=None):
    """Fix the results in args[0] into args[1].
    Returns 0 when done, 1 if a folder or a file is wrong (the message says which), 2 if the two folders are not given."""
    args = sys.argv[1:] if args is None else args
    if len(args) != 2:
        print("usage: python -m src.enrichment.fix_unreadable_replies <results folder> <where the fixed copy goes>", file=sys.stderr)
        return 2
    src, out = Path(args[0]), Path(args[1])
    if not src.is_dir():
        print(f"error: results folder not found: {src}", file=sys.stderr)
        return 1
    if out.resolve() == src.resolve():
        print("error: the fixed copy must go to a different folder, so the original results are kept", file=sys.stderr)
        return 1
    try:
        fixed_count = fix_folder(src, out)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("fixed", fixed_count, "replies")
    left = sum(len(r.get("missing", [])) for f in out.rglob("*.json") for r in json.loads(f.read_text(encoding="utf-8")))
    print("chunks still missing something:", left)
    return 0


if __name__ == "__main__":
    sys.exit(main())
