"""Load the enriched chunks into the Qdrant collection "enriched_chunks". Run from the project root with
    .venv/bin/python -m embedding.enriched_chunk.run_load_qdrant
(the Qdrant server must be running first)
"""

from embedding.src.load_qdrant import load_enriched

if __name__ == "__main__":
    load_enriched("embedding/plain_chunk", "embedding/enriched_chunk/summary_questions")
