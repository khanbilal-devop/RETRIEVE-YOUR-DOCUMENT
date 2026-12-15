"""Run the embedding layer: turn the chunks of every source into BGE-M3 vectors and save them.

Every source and every variant is saved the same way (see embed_chunks.vector_folder):
    output/embeddings/<variant folder>/<source>/vectors.npy, ids.json, info.json

    variant             folder                   used by
    plain               plain_chunk              Chroma "plain_chunks", and the "text" vector in Qdrant
    with_path           plain_chunk_with_path    Chroma "chunks_with_path"
    summary_questions   summary_questions        the "summary_questions" vector in Qdrant

Run from the repo root:
    python -m src.embedding.runner                                   all sources, all variants
    python -m src.embedding.runner --source docx --variant plain     one of each
    python -m src.embedding.runner --limit 20                        a quick try on 20 chunks (temporary folder)

A folder that already has vectors.npy is skipped, so a second run only does what is missing.
Use --force to make it again. The exit code is 0 when every run worked, 1 if one failed.
"""

import argparse
import sys
import tempfile

from src.embedding.embed_chunks import SOURCES, VARIANT_FOLDERS, embed_variant, load_model, vector_folder


def plan(sources, variants, force):
    """The (variant, source) pairs to embed, and the ones skipped because their vectors exist."""
    to_do, skipped = [], []
    for source in sources:
        for variant in variants:
            if (vector_folder(variant, source) / "vectors.npy").exists() and not force:
                skipped.append((variant, source))
            else:
                to_do.append((variant, source))
    return to_do, skipped


def main(argv=None):
    """Embed the chosen sources and variants. Returns 0 if all worked, 1 if any failed."""
    parser = argparse.ArgumentParser(description="Embed the chunks with BGE-M3.")
    parser.add_argument("--source", choices=["all", *SOURCES], default="all", help="which source to embed")
    parser.add_argument("--variant", choices=["all", *VARIANT_FOLDERS], default="all", help="which text version")
    parser.add_argument("--force", action="store_true", help="embed again even if the vectors exist")
    parser.add_argument("--limit", type=int, default=None,
                        help="embed only the first N chunks, as a quick try (saved to a temporary folder)")
    args = parser.parse_args(argv)

    sources = SOURCES if args.source == "all" else [args.source]
    variants = list(VARIANT_FOLDERS) if args.variant == "all" else [args.variant]

    if args.limit:
        print("quick try: the vectors go to a temporary folder, the real ones are not touched")

    to_do, skipped = plan(sources, variants, args.force or bool(args.limit))
    for variant, source in skipped:
        print(f"skip {variant} / {source}: {vector_folder(variant, source)} already has vectors (use --force)")
    if not to_do:
        print("nothing to embed")
        return 0

    model = load_model()                  # load once, use for every run
    failed = 0
    for variant, source in to_do:
        print(f"== {variant} / {source} ==")
        # A quick try must never overwrite the real vectors, so it saves to a throw-away folder.
        folder = tempfile.mkdtemp(prefix="embedding_try_") if args.limit else vector_folder(variant, source)
        try:
            embed_variant(variant, folder, args.limit, source=source, model=model)
        except (OSError, ValueError) as error:
            # One failing run does not stop the others; the exit code remembers it.
            print(f"error: {variant} / {source}: {error}", file=sys.stderr)
            failed += 1
        except SystemExit as stop:
            # embed_variant stops when a text is longer than the model can read.
            print(f"error: {variant} / {source}: {stop}", file=sys.stderr)
            failed += 1
    print(f"embedded {len(to_do) - failed} of {len(to_do)}, skipped {len(skipped)}, failed {failed}")
    return 1 if failed else 0


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
