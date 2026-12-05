"""Embed the chunks as: plain. Run from the project root with
    .venv/bin/python -m embedding.plain_chunk.run_embedding
"""

from pathlib import Path

from embedding.src.embed_chunks import embed_variant

LIMIT = None   # set a number (for example 20) to try it on a few chunks first

if __name__ == "__main__":
    embed_variant("plain", Path(__file__).parent, LIMIT)
