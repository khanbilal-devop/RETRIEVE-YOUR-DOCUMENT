"""Find the top 5 chunks for every benchmark question in the with-path chunks: the heading path, then the chunk text.

Searches the Chroma collection chunks_with_path (Markdown) or chunks_with_path_docx, chunks_with_path_pymupdf, chunks_with_path_docling,
each question only inside its own company. The search itself is in src/retrieval/common.py.

Run from the project root, with the Chroma server running (chroma run --path output/indexes/chroma_db --port 8000):
    python -m src.retrieval.with_path.retrieve_top5                           (searches chunks_with_path)
    python -m src.retrieval.with_path.retrieve_top5 chunks_with_path_docling  (another source)
The result goes to data/retrieval/company_filter/<collection>_filtered_top5.json.
"""

import sys

from src.retrieval.common import pick_collection, retrieve_chroma_top5

COLLECTION = "chunks_with_path"   # the Markdown collection; the other sources add _docx, _pymupdf or _docling


def main(argv=None):
    """Check the collection name, then search it."""
    collection = pick_collection(sys.argv if argv is None else argv, COLLECTION)
    retrieve_chroma_top5(collection)


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    main()
