"""PDF parsing with two libraries, so we can compare them on the same files.

``pymupdf_parser.py`` reads the text and tables with PyMuPDF; ``docling_parser.py`` uses Docling's
layout model and borrows some helpers from the PyMuPDF parser. Both use the PDF's outline for the
headings and give the same shape. Each has its own runner, and their output goes to separate
folders (``output/parsed/<company>/pdf/pymupdf`` and ``.../pdf/docling``).
"""
