"""Embed the chunks as: summary_questions. Run from the project root with
    .venv/bin/python -m embedding.enriched_chunk.summary_questions.run_embedding
"""

from pathlib import Path

from embedding.src.embed_chunks import embed_variant

LIMIT = None   # set a number (for example 20) to try it on a few chunks first

if __name__ == "__main__":
    embed_variant("summary_questions", Path(__file__).parent, LIMIT)
