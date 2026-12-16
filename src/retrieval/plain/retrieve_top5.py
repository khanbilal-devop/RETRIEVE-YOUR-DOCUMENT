"""Find the top 5 chunks for every benchmark question in the plain chunks: the chunk text only.

Searches the Chroma collection plain_chunks (Markdown) or plain_chunks_docx, plain_chunks_pymupdf, plain_chunks_docling,
each question only inside its own company. The search itself is in src/retrieval/common.py.

Run from the project root, with the Chroma server running (chroma run --path output/indexes/chroma_db --port 8000):
    python -m src.retrieval.plain.retrieve_top5                    (searches plain_chunks)
    python -m src.retrieval.plain.retrieve_top5 plain_chunks_docling   (another source)
The result goes to data/retrieval/company_filter/<collection>_filtered_top5.json.
"""

import sys

from src.retrieval.common import pick_collection, retrieve_chroma_top5

COLLECTION = "plain_chunks"   # the Markdown collection; the other sources add _docx, _pymupdf or _docling


def main(argv=None):
    """Check the collection name, then search it."""
    collection = pick_collection(sys.argv if argv is None else argv, COLLECTION)
    retrieve_chroma_top5(collection)


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    main()
