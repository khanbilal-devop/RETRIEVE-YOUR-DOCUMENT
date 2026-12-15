"""Layer 2, parsing: turn each registered file into a tree of sections and typed blocks.

There is one parser per source, each in its own folder: ``md/`` (Markdown), ``docx/`` (Word) and
``pdf/`` (two PDF parsers, PyMuPDF and Docling, to compare them). Each parser has a runner that
parses every file of its source and saves one JSON file per document under ``output/parsed``.
``common.py`` holds the steps the four runners share. ``runner.py`` is the entry point:
``python -m src.parsing.runner`` (all four sources) or ``--source md|docx|pdf_pymupdf|pdf_docling``.
"""
