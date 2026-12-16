"""Run the indexing layer: load the saved vectors of every source into the vector stores.

    store    collection per source (md has no ending; the others add _docx, _pymupdf, _docling)
    chroma   plain_chunks, chunks_with_path            from output/embeddings/plain_chunk/<source>/ and
                                                       output/embeddings/plain_chunk_with_path/<source>/
    qdrant   enriched_chunks                           the "text" vector from output/embeddings/plain_chunk/<source>/,
                                                       the "summary_questions" vector from
                                                       output/embeddings/summary_questions/<source>/, and a BM25 keyword index

Start the servers first:
    chroma run --path output/indexes/chroma_db --port 8000
    docker start qdrant

Run from the repo root:
    python -m src.indexing.runner                                    both stores, all sources
    python -m src.indexing.runner --store chroma --source docx       one of each

Each collection is deleted and made again, so a second run gives the same result.
The exit code is 0 when every load worked, 1 if one failed (the message says which and why).
"""

import argparse
import sys

from src.embedding.embed_chunks import SOURCES, short_name, vector_folder

# Chroma: variant -> start of the collection name.
CHROMA_COLLECTIONS = {"plain": "plain_chunks", "with_path": "chunks_with_path"}
QDRANT_COLLECTION = "enriched_chunks"
STORES = ["chroma", "qdrant"]


def collection_name(start, source):
    """md keeps the plain name; the others add their source: plain_chunks_docx, enriched_chunks_docling, ..."""
    return start if source == "md" else start + "_" + short_name(source)


def check_vectors(*folders):
    """Stop with a clear message if a vector folder is missing a file. Embed it first (src.embedding.runner)."""
    for folder in folders:
        for name in ("vectors.npy", "ids.json"):
            if not (folder / name).is_file():
                raise FileNotFoundError(f"{folder / name} is missing; run python -m src.embedding.runner first")


def plan(stores, sources):
    """Every load to do, in order: (store, collection name, source, vector folders)."""
    loads = []
    for source in sources:
        if "chroma" in stores:
            for variant, start in CHROMA_COLLECTIONS.items():
                loads.append(("chroma", collection_name(start, source), source, [vector_folder(variant, source)]))
        if "qdrant" in stores:
            folders = [vector_folder("plain", source), vector_folder("summary_questions", source)]
            loads.append(("qdrant", collection_name(QDRANT_COLLECTION, source), source, folders))
    return loads


def load_one(store, collection, source, folders):
    """Load one collection. The store library is imported only here, so a Chroma run does not need Qdrant."""
    check_vectors(*folders)
    if store == "chroma":
        from src.indexing.load_chroma import load_variant
        load_variant(folders[0], collection, source=source)
    else:
        from src.indexing.load_qdrant import load_enriched
        load_enriched(folders[0], folders[1], collection=collection, source=source)


def main(argv=None):
    """Load the chosen stores and sources. Returns 0 if all worked, 1 if any failed."""
    parser = argparse.ArgumentParser(description="Load the saved vectors into Chroma and Qdrant.")
    parser.add_argument("--store", choices=["all", *STORES], default="all", help="which vector store")
    parser.add_argument("--source", choices=["all", *SOURCES], default="all", help="which source to load")
    args = parser.parse_args(argv)

    stores = STORES if args.store == "all" else [args.store]
    sources = SOURCES if args.source == "all" else [args.source]

    failed = 0
    loads = plan(stores, sources)
    for store, collection, source, folders in loads:
        print(f"== {store}: {collection} ==")
        try:
            load_one(store, collection, source, folders)
        except SystemExit as stop:
            # The load functions stop when the ids and the vectors do not match.
            print(f"error: {collection}: {stop}", file=sys.stderr)
            failed += 1
        except Exception as error:
            # A server that is not running, a missing file, ... One failure does not stop the others.
            print(f"error: {collection}: {type(error).__name__}: {error}", file=sys.stderr)
            failed += 1
    print(f"loaded {len(loads) - failed} of {len(loads)} collections, failed {failed}")
    return 1 if failed else 0


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
