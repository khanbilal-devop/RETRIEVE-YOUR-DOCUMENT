"""Pick the 50 test chunks for the model comparison. The pick is repeatable.

What it is for: we compare several models on the same 50 chunks, so every model
gets exactly the same input. This script chooses those 50 and saves their ids.
The enrichment scripts read the saved file, not this script.

Run it from the project folder:  python3 enrichment/enrich-chunk/pick_50_test_chunks.py
It reads data/chunks (and data/dataset, to find the longest document)
and writes enrichment/sample/sample_50.json.

Run it again only if the chunks change (for example after re-chunking), or if you
want a different sample (change SEED or QUOTAS first). With the same settings
and the same chunks it always gives the same 50.

The recipe:
- 10 chunks per company.
- Per company, a set number of tables, lists, normal prose and tiny prose (QUOTAS below).
  Tables are picked more often than their share, because they are the hard ones.
- A few chunks are put in on purpose (PLANTED below): the ones that broke the first
  full run, and a few that show known problems.
- The rest of each group is picked at random with a fixed seed, so the same command
  always gives the same 50.
- At most 2 chunks from one document.
"""

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHUNKS_DIR = ROOT / "data" / "chunks"
OUT_FILE = ROOT / "enrichment" / "sample" / "sample_50.json"

SEED = 5130  # the course number; change it and you get a different (but still repeatable) sample
MAX_PER_DOCUMENT = 2
TINY_WORDS = 30  # prose under this many words counts as tiny (contact lines, closings)

# How many chunks of each group to take, per company. Each company adds up to 10.
QUOTAS = {
    "Aventro Motors": {"table": 1, "list": 4, "prose_normal": 3, "prose_tiny": 2},
    "Cendara University": {"table": 1, "list": 5, "prose_normal": 3, "prose_tiny": 1},
    "CloudWay-24": {"table": 1, "list": 4, "prose_normal": 2, "prose_tiny": 3},
    "Velvera Technologies": {"table": 3, "list": 4, "prose_normal": 2, "prose_tiny": 1},
    "ZX Bank": {"table": 2, "list": 5, "prose_normal": 2, "prose_tiny": 1},
}

# Chunks that go in on purpose: (company, chunk file name without .json, chunk number, why).
PLANTED = [
    ("Velvera Technologies", "phone_catalog", 14, "gave bad JSON in run 2 (big spec table)"),
    ("Velvera Technologies", "velvera_core", 5, "gave bad JSON in run 2 (long spec list)"),
    ("Velvera Technologies", "build_your_own", 2, "gave bad JSON in run 2 (big options table)"),
    ("Cendara University", "student_handbook", 1, "gave bad JSON in run 2 (table of contents)"),
    ("Aventro Motors", "aventro motors variants & pricing", 3, "the car name (Aero) is only in the path"),
    ("Aventro Motors", "sell your car in 3 easy steps", 12, "address block that repeats in other documents"),
]


def clean(name):
    """Make two file names comparable: one kind of dash, one space, no capitals."""
    for dash in "–—‐‑":
        name = name.replace(dash, "-")
    return " ".join(name.lower().split())


def kind_of(text):
    """table, list or prose, from how the chunk text looks."""
    lines = [line for line in text.split("\n") if line.strip()]
    rows = sum(1 for line in lines if line.startswith("- ") and " | " in line and ": " in line)
    if rows >= 2 or (len(lines) == 1 and lines[0].startswith("- ") and lines[0].count(" | ") >= 2):
        return "table"
    if sum(1 for line in lines if re.match(r"^\s*(- |\d+\. )", line)) >= 2:
        return "list"
    return "prose"


def group_of(text):
    """The group a chunk belongs to in QUOTAS."""
    kind = kind_of(text)
    if kind != "prose":
        return kind
    return "prose_tiny" if len(text.split()) < TINY_WORDS else "prose_normal"


# ---- read every chunk --------------------------------------------------------------

chunks = []
for chunk_file in sorted(CHUNKS_DIR.glob("*/md/*.json")):
    company = chunk_file.parent.parent.name
    for number, chunk in enumerate(json.loads(chunk_file.read_text(encoding="utf-8")), start=1):
        chunks.append(
            {
                "id": chunk["id"],
                "company": company,
                "file": str(chunk_file.relative_to(CHUNKS_DIR)),
                "chunk_number": number,
                "group": group_of(chunk["text"]),
                "words": len(chunk["text"].split()),
            }
        )

by_place = {(c["company"], clean(Path(c["file"]).stem), c["chunk_number"]): c for c in chunks}
document_size = {}  # characters of each original document, to find the longest one
for doc in (ROOT / "data" / "dataset" / "datasets").glob("*/md/*.md"):
    document_size[(doc.parent.parent.name, clean(doc.stem))] = doc.stat().st_size

# ---- 1. the chunks put in on purpose -------------------------------------------------

picked = {}  # chunk id -> record
left = {company: dict(groups) for company, groups in QUOTAS.items()}  # quota still to fill
per_document = {}


def take(chunk, reason):
    company, document = chunk["company"], (chunk["company"], clean(Path(chunk["file"]).stem))
    if left[company][chunk["group"]] < 1:
        raise SystemExit(f"no room left for {chunk['file']} #{chunk['chunk_number']} in {company} / {chunk['group']}")
    left[company][chunk["group"]] -= 1
    per_document[document] = per_document.get(document, 0) + 1
    picked[chunk["id"]] = {**chunk, "reason": reason}


for company, name, number, why in PLANTED:
    take(by_place[(company, clean(name), number)], "put in on purpose: " + why)

# The longest document that has chunks: take its biggest chunk (also tests a long prompt).
documents_with_chunks = {(c["company"], clean(Path(c["file"]).stem)) for c in chunks}
longest = max(documents_with_chunks, key=lambda document: document_size.get(document, 0))
biggest = max((c for c in chunks if (c["company"], clean(Path(c["file"]).stem)) == longest), key=lambda c: c["words"])
take(biggest, "put in on purpose: biggest chunk of the longest document")

# ---- 2. fill the rest of each group at random, with the fixed seed --------------------

for company, groups in QUOTAS.items():
    for group in groups:
        pool = sorted(
            (c for c in chunks if c["company"] == company and c["group"] == group and c["id"] not in picked),
            key=lambda c: (c["file"], c["chunk_number"]),  # a fixed order before shuffling
        )
        random.Random(f"{SEED}-{company}-{group}").shuffle(pool)
        for chunk in pool:
            if left[company][group] == 0:
                break
            document = (company, clean(Path(chunk["file"]).stem))
            if per_document.get(document, 0) >= MAX_PER_DOCUMENT:
                continue
            take(chunk, "random pick")
        if left[company][group] != 0:
            raise SystemExit(f"not enough chunks for {company} / {group}")

# ---- 3. save ------------------------------------------------------------------------

sample = sorted(picked.values(), key=lambda c: (c["company"], c["file"], c["chunk_number"]))
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
OUT_FILE.write_text(
    json.dumps({"seed": SEED, "max_per_document": MAX_PER_DOCUMENT, "quotas": QUOTAS, "chunks": sample}, indent=2) + "\n",
    encoding="utf-8",
)
print(f"saved {len(sample)} chunks to {OUT_FILE.relative_to(ROOT)}")
