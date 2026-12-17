"""The four sources of the benchmark, and the name each layer uses for them.

The same document comes as Markdown, Word and PDF, and the PDF is read by two parsers, so there
are four sources. The layers name them slightly differently; this table keeps them together.
"""

# The pipeline's own name -> the names the layers use.
#   parsing:    the --source of python -m src.parsing.runner
#   embedding:  the --source of the embedding and indexing runners
#   format:     the folder of the registry (both PDF sources share pdf)
#   folder:     the folder under parsed/, chunks/ and enriched_chunks/ inside each company
#   collection: the ending of the collection names (md has none)
SOURCES = {
    "md": {"parsing": "md", "embedding": "md", "format": "md", "folder": "md", "collection": ""},
    "docx": {"parsing": "docx", "embedding": "docx", "format": "docx", "folder": "docx", "collection": "_docx"},
    "pymupdf": {"parsing": "pdf_pymupdf", "embedding": "pdf/pymupdf", "format": "pdf",
                "folder": "pdf/pymupdf", "collection": "_pymupdf"},
    "docling": {"parsing": "pdf_docling", "embedding": "pdf/docling", "format": "pdf",
                "folder": "pdf/docling", "collection": "_docling"},
}
ALL_SOURCES = list(SOURCES)

# The three chunk types: (retrieval module, collection name start, the retrieval files it writes).
CHUNK_TYPES = [
    ("plain", ["src.retrieval.plain.retrieve_top5"], "plain_chunks", ["plain_chunks_top5.json"]),
    ("with_path", ["src.retrieval.with_path.retrieve_top5"], "chunks_with_path", ["chunks_with_path_top5.json"]),
    ("enriched", ["src.retrieval.enriched.retrieve_top50", "src.retrieval.enriched.rerank_top5"],
     "enriched_chunks", ["enriched_chunks_top50.json", "enriched_chunks_reranked_top5.json"]),
]


def read_sources(text):
    """Turn 'all' or 'md,docx' into a list of source names. Stops with a message on an unknown name."""
    text = (text or "all").strip()
    if text == "all":
        return list(ALL_SOURCES)
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in SOURCES]
    if unknown or not names:
        raise SystemExit(f"error: unknown source {', '.join(unknown) or repr(text)}; "
                         f"use all or some of: {', '.join(ALL_SOURCES)} (comma-separated)")
    # Keep the usual order, and each name once.
    return [name for name in ALL_SOURCES if name in names]
