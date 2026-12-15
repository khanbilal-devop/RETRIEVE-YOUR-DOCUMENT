"""Embed every chunk with the BGE-M3 model and save the vectors.

One script does the work for all three text versions ("variants"):
  plain      the chunk text only
  with_path  the heading path, then the chunk text
  enriched   the path, the text, then the summary, questions, keywords and related words
  summary_questions   the summary, then the questions (no chunk text, no path)

The small run_embedding.py in each sub-folder calls embed_variant() with its own variant.
"""

import json
import os
import time
from pathlib import Path

import numpy as np

from src.config.config import load_config, path_setting
from src.config.constants import ENRICHED_CHUNKS_DIR, MODELS_DIR

MODEL_NAME = "BAAI/bge-m3"
BATCH_SIZE = 16   # how many chunks the model reads at the same time


def read_chunks(limit, source=None):
    """Read all chunks of one source, in the same order every time.

    The chunks come from output/enriched_chunks. The enriched files hold the original chunk fields
    plus the "enrichment" block, so every variant can be built from them. (They hold the same
    chunks, in the same order, as output/chunks.)
    source = md, docx, pdf/pymupdf or pdf/docling (None = md).
    limit = how many chunks to keep (None = all).
    """
    folder = path_setting(load_config(), ENRICHED_CHUNKS_DIR)
    pattern = f"*/{source or 'md'}/*.json"
    chunks = []
    for file in sorted(folder.glob(pattern)):                # sorted = same order every run
        chunks.extend(json.loads(file.read_text(encoding="utf-8")))
    if limit:
        chunks = chunks[:limit]
    return chunks


def where_key(chunk):
    """What a location counts in: "line" for Markdown, "page" for PDF, "position" for DOCX."""
    for key in ("line", "page", "position"):
        if key in chunk["locations"][0]:
            return key
    raise ValueError("a location with no line, page or position: " + chunk["id"])


def make_text(chunk, variant):
    """Build the text that will be turned into a vector. This is the only part that differs."""
    if variant == "plain":
        return chunk["text"]

    if variant == "with_path":
        return chunk["path"] + "\n" + chunk["text"]

    if variant == "enriched":
        e = chunk["enrichment"]
        lines = [chunk["path"], chunk["text"]]
        # Add a line only when the model gave something for it.
        if e["summary"]:
            lines.append("Summary: " + e["summary"])
        if e["questions"]:
            lines.append("Questions: " + " | ".join(e["questions"]))
        if e["keywords"]:
            lines.append("Keywords: " + ", ".join(e["keywords"]))
        if e["related_words"]:
            lines.append("Related words: " + ", ".join(e["related_words"]))
        return "\n".join(lines)

    if variant == "summary_questions":
        e = chunk["enrichment"]
        lines = [e["summary"]]
        # Add the questions only when the model gave some (41 chunks have none).
        if e["questions"]:
            lines.extend(e["questions"])     # one question per line
        return "\n".join(lines)

    raise ValueError("unknown variant: " + variant)


def load_model():
    """Load BGE-M3 from the project's own models folder (embedding/models)."""
    # These two lines must come BEFORE the library is imported below.
    os.environ["HF_HOME"] = str(path_setting(load_config(), MODELS_DIR))   # where the model files are
    os.environ["HF_HUB_OFFLINE"] = "1"                                     # do not go online

    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"   # mps = the Mac's GPU
    print("device:", device)
    return SentenceTransformer(MODEL_NAME, device=device)


def embed_variant(variant, output_folder, limit=None, source=None, model=None):
    """Embed all chunks for one variant and save the result in output_folder.
    source = which chunks (None = the Markdown ones, see read_chunks). model = an already loaded
    model, so several runs in a row load it only once."""
    start = time.time()
    chunks = read_chunks(limit, source)
    ids = [chunk["id"] for chunk in chunks]
    texts = [make_text(chunk, variant) for chunk in chunks]
    print("variant:", variant, "| source:", source or "md", "| chunks:", len(texts))

    if model is None:
        model = load_model()

    # Count the tokens of every text. If one is longer than the model can read, stop.
    token_lists = model.tokenizer(texts)["input_ids"]
    longest = max(len(tokens) for tokens in token_lists)
    print("longest text:", longest, "tokens | model limit:", model.max_seq_length)
    if longest > model.max_seq_length:
        raise SystemExit("A text is longer than the model limit, so it would be cut off. Stopping.")

    # The model turns every text into 1024 numbers. normalize = scale each vector to length 1.
    vectors = model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=True)

    # Save: the vectors, the ids (same order), and a small info file.
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    np.save(output_folder / "vectors.npy", vectors)
    (output_folder / "ids.json").write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
    info = {
        "variant": variant,
        "source": source or "md",
        "model": MODEL_NAME,
        "chunks": len(ids),
        "vector_size": int(vectors.shape[1]),
        "longest_text_tokens": longest,
        "seconds": round(time.time() - start, 1),
    }
    (output_folder / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("saved", vectors.shape, "to", output_folder)
