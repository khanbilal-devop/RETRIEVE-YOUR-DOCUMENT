"""Layer 1, ingestion: register every file of the dataset before any content is read.

``ingest.py`` has the logic (``ingest()``): it names each file, checks its real format, gives it an
id (the SHA-256 of its bytes) and writes the registries under ``output/registry``. ``runner.py`` is the
command-line entry point: ``python -m src.ingestion.runner``.
"""
