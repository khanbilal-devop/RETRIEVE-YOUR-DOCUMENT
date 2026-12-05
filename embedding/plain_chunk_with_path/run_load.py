"""Load the plain_chunk_with_path vectors into the Chroma collection "chunks_with_path". Run from the project root with
    .venv/bin/python -m embedding.plain_chunk_with_path.run_load
(the Chroma server must be running first)
"""

from pathlib import Path

from embedding.src.load_chroma import load_variant

if __name__ == "__main__":
    load_variant(Path(__file__).parent, "chunks_with_path")
