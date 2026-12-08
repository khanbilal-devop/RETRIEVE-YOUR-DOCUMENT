"""Embed the plain and with_path chunks of the other formats, and load them into Chroma.

The Markdown chunks have their own folders (plain_chunk, plain_chunk_with_path). This file does
the same two variants for the three other sources, so all formats can be searched the same way:

    source        vectors saved in                                 Chroma collection
    docx          embedding/formats/<variant>/docx/                plain_chunks_docx, chunks_with_path_docx
    pdf/pymupdf   embedding/formats/<variant>/pymupdf/             plain_chunks_pymupdf, ...
    pdf/docling   embedding/formats/<variant>/docling/             plain_chunks_docling, ...

Run from the project root:
    .venv/bin/python -m embedding.formats.run_formats embed     (makes the vectors, about 20 minutes)
    .venv/bin/python -m embedding.formats.run_formats load      (the Chroma server must be running first)
"""

import sys
from pathlib import Path

from embedding.src.embed_chunks import embed_variant, load_model
from embedding.src.load_chroma import load_variant

SOURCES = ["docx", "pdf/pymupdf", "pdf/docling"]

# variant name -> (folder name, start of the collection name). The same names as the Markdown ones.
VARIANTS = {
    "plain": ("plain_chunk", "plain_chunks"),
    "with_path": ("plain_chunk_with_path", "chunks_with_path"),
}

LIMIT = None   # set a number (for example 20) to try it on a few chunks first


def short_name(source):
    """docx -> docx, pdf/pymupdf -> pymupdf, pdf/docling -> docling."""
    return source.split("/")[-1]


def vector_folder(variant, source):
    return Path(__file__).parent / VARIANTS[variant][0] / short_name(source)


def collection_name(variant, source):
    return VARIANTS[variant][1] + "_" + short_name(source)


def embed_all():
    model = load_model()    # load once, use for all six runs
    for source in SOURCES:
        for variant in VARIANTS:
            embed_variant(variant, vector_folder(variant, source), LIMIT, source=source, model=model)


def load_all():
    for source in SOURCES:
        for variant in VARIANTS:
            print("loading", collection_name(variant, source))
            load_variant(vector_folder(variant, source), collection_name(variant, source), source=source)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "embed":
        embed_all()
    elif step == "load":
        load_all()
    else:
        raise SystemExit("say what to do: embed or load")
