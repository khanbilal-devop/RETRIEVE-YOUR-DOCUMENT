"""Layer 3, chunking: turn each parsed document into chunks, the units we search.

``chunk_builder.py`` holds the rules (``build_chunks()``), written up in ``docs/rules_for_chunking.md``;
change the doc first, then the code. ``runner.py`` chunks every parsed document of all four sources
and saves one JSON list per document under ``output/chunks``: ``python -m src.chunking.runner``.
"""
