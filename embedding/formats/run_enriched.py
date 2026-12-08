"""Embed the summary + questions of the other formats, and load each format into its own Qdrant collection.

The Markdown enriched chunks have their own folder (embedding/enriched_chunk) and the collection
"enriched_chunks". This file does the same for the three other sources:

    source        summary + questions vectors saved in                     Qdrant collection
    docx          embedding/formats/enriched_chunk/summary_questions/docx/      enriched_chunks_docx
    pdf/pymupdf   embedding/formats/enriched_chunk/summary_questions/pymupdf/   enriched_chunks_pymupdf
    pdf/docling   embedding/formats/enriched_chunk/summary_questions/docling/   enriched_chunks_docling

The "text" vectors of each collection are the plain ones made earlier (embedding/formats/plain_chunk/<source>/).

Run from the project root:
    .venv/bin/python -m embedding.formats.run_enriched embed    (makes the vectors, about 10 minutes)
    .venv/bin/python -m embedding.formats.run_enriched load     (the Qdrant server must be running: docker start qdrant)
"""

import sys
from pathlib import Path

from embedding.formats.run_formats import SOURCES, short_name, vector_folder
from embedding.src.embed_chunks import embed_variant, load_model
from embedding.src.load_qdrant import COLLECTION, load_enriched


def summary_folder(source):
    """Where the summary + questions vectors of one source are saved."""
    return Path(__file__).parent / "enriched_chunk" / "summary_questions" / short_name(source)


def collection_name(source):
    """docx -> enriched_chunks_docx, pdf/pymupdf -> enriched_chunks_pymupdf, ..."""
    return COLLECTION + "_" + short_name(source)


def embed_all():
    model = load_model()    # load once, use for all three runs
    for source in SOURCES:
        embed_variant("summary_questions", summary_folder(source), source=source, model=model)


def load_all():
    for source in SOURCES:
        print("loading", collection_name(source))
        load_enriched(vector_folder("plain", source), summary_folder(source),
                      collection=collection_name(source), source=source)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "embed":
        embed_all()
    elif step == "load":
        load_all()
    else:
        raise SystemExit("say what to do: embed or load")
