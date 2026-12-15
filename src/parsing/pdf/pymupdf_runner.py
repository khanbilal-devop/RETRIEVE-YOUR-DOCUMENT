"""Parse the PDF files in the registry with PyMuPDF and save each one as a JSON file.

For each company it reads ``<registry>/<company>/pdf/registry.jsonl``, parses every listed file
with ``parse_pdf_file`` and writes ``<parsed>/<company>/pdf/pymupdf/<doc_key>.json``.
The folder ``pymupdf`` keeps these files apart from the ones another PDF parser will write.
The steps shared with the other runners are in ``src/parsing/common.py``.

Run: ``python -m src.parsing.pdf.pymupdf_runner`` (paths come from ``default.yaml``).
"""

from __future__ import annotations

from pathlib import Path

from src.config.config import load_config
from src.parsing.common import run_and_print, run_source
from src.parsing.pdf.pymupdf_parser import parse_pdf_file

# The format and the parser this runner handles. Used in folder names.
FORMAT = "pdf"
PARSER = "pymupdf"


def run(dataset_dir: Path, registry_dir: Path, parsed_dir: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    """Parse every PDF in the registry. Returns what was saved and what went wrong."""
    # parse_pdf_file is looked up when the run starts, so a test can swap it for a fake.
    return run_source(dataset_dir, registry_dir, parsed_dir, FORMAT, lambda path: parse_pdf_file(path), PARSER)


def main() -> int:
    """The command-line entry point. Returns 0 when the run finished (problems are printed), 1 if it could not run."""
    # Read default.yaml, run, and print what happened.
    return run_and_print(run, load_config())


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
