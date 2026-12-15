"""Make the blind reading pack for the enrichment comparison.

Run it from the project folder:  python3 experiments/enrichment/evaluation/make_reading_pack.py

It reads the 50 sample chunks and each model's outputs, and writes two files next to this script:
  - reading_pack.md : every chunk with the four models' outputs side by side, labelled A, B, C, D
  - reading_key.json: which letter is which model, for each chunk. Do not open it while reading.

The letters are shuffled for each chunk with a fixed seed, so the pack comes out the same every
time, and within one chunk a letter is the same model for every field.
A field that has no results yet shows "(no results yet)". So the pack can be made again when more
results arrive, and the letters stay the same.
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]            # the project folder
ENRICH = ROOT / "experiments" / "enrichment"
SAMPLE_FILE = ENRICH / "sample50.json"
CHUNKS_DIR = ROOT / "output" / "chunks"
OUT_DIR = Path(__file__).resolve().parent

SEED = 5130
MODELS = ["Qwen2.5-7B-Instruct", "Qwen2.5-32B-Instruct", "Qwen3-32B", "Mistral-Small-3.2-24B-Instruct-2506"]
LETTERS = "ABCD"

# Each field, the folder its results are in, and the title used in the pack.
FIELDS = [
    ("summary", "summary_and_questions_enrichment", "Summary"),
    ("questions", "summary_and_questions_enrichment", "Questions"),
    ("keywords", "keyword_enrichment", "Keywords"),
    ("related_words", "related_words_enrichment", "Related words"),
]


def load_results(folder, model):
    """All results of one model in one enrichment folder, as {chunk id: result}."""
    results = {}
    for result_file in (ENRICH / folder / model).glob("*/md/*.json"):
        for result in json.loads(result_file.read_text(encoding="utf-8")):
            results[result["id"]] = result
    return results


def show(field, result):
    """One model's output for one field, written for reading."""
    if result is None:
        return "(missing)"
    if "error" in result:
        return "(bad reply, nothing usable)"
    value = result.get(field)
    if field == "summary":
        return value
    if not value:
        return "(empty list)"
    if field == "questions":
        return "\n" + "\n".join(f"    {number}. {question}" for number, question in enumerate(value, start=1))
    return " · ".join(value)


# ---- read the sample, the chunks and every model's results --------------------------

sample = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))["chunks"]

chunks = {}
for item in sample:
    for chunk in json.loads((CHUNKS_DIR / item["file"]).read_text(encoding="utf-8")):
        if chunk["id"] == item["id"]:
            chunks[chunk["id"]] = chunk

results = {(folder, model): load_results(folder, model) for _, folder, _ in FIELDS for model in MODELS}
available = {field: any(results[(folder, model)] for model in MODELS) for field, folder, _ in FIELDS}

# ---- write the pack --------------------------------------------------------------------

lines = [
    "# Reading pack (blind)",
    "",
    "Each chunk shows the four models' outputs as A, B, C and D. The letters are shuffled for every",
    "chunk, so a letter is not the same model from one chunk to the next. The rubric is in README.md.",
    "",
    "Fields in this pack: " + ", ".join(title for field, _, title in FIELDS if available[field]) + ".",
    "",
]
key = {}

for number, item in enumerate(sample, start=1):
    chunk = chunks[item["id"]]
    order = MODELS[:]
    random.Random(f"{SEED}-{item['id']}").shuffle(order)   # the same shuffle every time for this chunk
    key[item["id"]] = dict(zip(LETTERS, order))

    lines += [
        f"## Chunk {number} of {len(sample)}",
        "",
        f"- id: `{item['id']}`",
        f"- {item['company']} | {item['group'].replace('_', ' ')} | {item['words']} words",
        f"- path: {chunk['path'] or '(none)'}",
        "",
    ]
    lines += ["> " + line if line.strip() else ">" for line in chunk["text"].split("\n")]
    lines.append("")

    for field, folder, title in FIELDS:
        lines.append(f"**{title}**")
        if not available[field]:
            lines += ["", "(no results yet)", ""]
            continue
        lines.append("")
        for letter, model in zip(LETTERS, order):
            lines.append(f"- {letter}: {show(field, results[(folder, model)].get(item['id']))}")
        lines.append("")
    lines += ["---", ""]

(OUT_DIR / "reading_pack.md").write_text("\n".join(lines), encoding="utf-8")
(OUT_DIR / "reading_key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")

print(f"wrote reading_pack.md with {len(sample)} chunks")
print("fields with results: " + ", ".join(field for field in available if available[field]))
print("fields still waiting: " + (", ".join(field for field in available if not available[field]) or "none"))
