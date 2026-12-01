"""The script used in run 2 (copy of ~/scripts/enrich_all.py on the Explorer cluster).

Loads the model once, then loops over every chunk file and every chunk in it.
It skips files that already have output, so a job that is cut off can be followed by
another one that carries on. It checks what is left BEFORE loading the model.
"""

import json
import os
import sys
import time
from pathlib import Path

MODEL = os.path.expanduser("~/models/Qwen2.5-7B-Instruct")
CHUNKS_DIR = Path(os.path.expanduser("~/data/chunks"))
DOCS_DIR = Path(os.path.expanduser("~/data/document"))
OUT_DIR = Path(os.path.expanduser(os.environ.get("OUT_DIR", "~/enriched")))
MAX_FILES = None

SYSTEM = """You help a search system. You get a whole document and one chunk from it.
Use the document only to understand the chunk. Describe only what the chunk itself says.

Reply with JSON only, with these keys:

- "summary": one or two plain sentences about the chunk.

- "questions": up to 5 questions that this chunk answers.
  Each question must be fully answered by the chunk text.
  Never ask about anything the chunk does not say.
  Five is the most, not a target. Give only as many as the chunk supports.
  If it supports just one question, give just one.

- "keywords": up to 8 important words or short phrases (1 to 4 words) from the chunk.
  Copy each one letter for letter from the chunk text, with the same spelling, the same
  word form and the same word order. Do not change plural or tense, do not reorder words,
  do not join words from different places, and do not change capital letters or quote marks.
  Take words only from the chunk, never from the rest of the document.
  Before you list one, find it in the chunk. If you cannot find it exactly, leave it out.
  Fewer keywords is fine. Prefer names, numbers and technical terms.

- "related_words": different words a person might type to look for the ideas in this chunk,
  such as synonyms. Do not add words about the general topic of the document,
  or about things the chunk does not mention."""


def clean(name):
    """Make two file names comparable: one kind of dash, one space, no capitals."""
    for dash in "–—‐‑":
        name = name.replace(dash, "-")
    return " ".join(name.lower().split())


# ---- work out what is left, BEFORE touching the GPU --------------------------

chunk_files = sorted(CHUNKS_DIR.glob("*/md/*.json"))[:MAX_FILES]
documents = {
    (path.parent.parent.name, clean(path.stem)): path
    for path in DOCS_DIR.glob("*/md/*.md")
}

# A file is done if its output already exists.
todo = [f for f in chunk_files if not (OUT_DIR / f.relative_to(CHUNKS_DIR)).exists()]
print(f"{len(chunk_files) - len(todo)} files already done, {len(todo)} left", flush=True)

if not todo:
    print("all done, nothing to do", flush=True)
    sys.exit(0)

# ---- load the model ONCE ------------------------------------------------------

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")


def ask_model(document, chunk):
    user = f"""Section path: {chunk['path']}

Whole document:
{document}

The chunk to describe:
{chunk['text']}"""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("cuda")
    output = model.generate(**inputs, max_new_tokens=800, do_sample=False)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def read_reply(reply, chunk_text):
    start, end = reply.find("{"), reply.rfind("}")
    try:
        result = json.loads(reply[start : end + 1])
    except json.JSONDecodeError:
        return {"error": "bad json", "raw_reply": reply}
    text = chunk_text.lower()
    keywords = result.get("keywords", [])
    result["keywords"] = [k for k in keywords if k.lower() in text]
    result["dropped_keywords"] = [k for k in keywords if k.lower() not in text]
    return result


started = time.time()
done = 0

for chunk_file in todo:
    company = chunk_file.parent.parent.name
    doc_path = documents.get((company, clean(chunk_file.stem)))
    if doc_path is None:
        print("NO DOCUMENT FOUND:", company, "/", chunk_file.name, flush=True)
        continue

    document = doc_path.read_text()
    chunks = json.loads(chunk_file.read_text())

    for chunk in chunks:
        reply = ask_model(document, chunk)
        chunk["enrichment"] = read_reply(reply, chunk["text"])
        done += 1

    out_file = OUT_DIR / chunk_file.relative_to(CHUNKS_DIR)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    temp_file = out_file.with_name(out_file.name + ".tmp")
    temp_file.write_text(json.dumps(chunks, indent=2))
    temp_file.replace(out_file)  # rename: the file only appears when it is complete
    print(f"saved {company} / {chunk_file.name} | {done} chunks | {time.time() - started:.0f}s", flush=True)

print("finished.", done, "chunks in", f"{time.time() - started:.0f}s")
print("GPU memory used (GB):", torch.cuda.memory_allocated() / 1e9)
