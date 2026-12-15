"""Parse the DOCX files in the registry and save each one as a JSON file.

For each company it reads ``<registry>/<company>/docx/registry.jsonl``, parses every listed file
with ``parse_docx_file`` and writes ``<parsed>/<company>/docx/<doc_key>.json``. There is one DOCX
parser, so there is no folder per parser as there is for PDF.
The steps shared with the other runners are in ``src/parsing/common.py``.

Run: ``python -m src.parsing.docx.docx_runner`` (paths come from ``default.yaml``).
"""

from __future__ import annotations

from pathlib import Path

from src.config.config import load_config
from src.parsing.common import run_and_print, run_source
from src.parsing.docx.docx_parser import parse_docx_file

# The format this runner handles. Used in folder names.
FORMAT = "docx"


def parse(path: Path) -> tuple[dict, list[str]]:
    """Parse one DOCX file. DOCX has no outline to check, so nothing is ever missed."""
    return parse_docx_file(path), []


def run(dataset_dir: Path, registry_dir: Path, parsed_dir: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    """Parse every DOCX file in the registry. Returns what was saved and what went wrong."""
    return run_source(dataset_dir, registry_dir, parsed_dir, FORMAT, parse)


def main() -> int:
    """The command-line entry point. Returns 0 when the run finished (problems are printed), 1 if it could not run."""
    # Read default.yaml, run, and print what happened.
    return run_and_print(run, load_config())


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
