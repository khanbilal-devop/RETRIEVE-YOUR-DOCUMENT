"""Run the parsing layer: parse the registered documents of one source, or of all four.

Sources: ``md`` (Markdown), ``docx`` (Word), ``pdf_pymupdf`` and ``pdf_docling`` (PDF, two parsers).
Each source has its own runner module; this file picks which of them to run.

Run: ``python -m src.parsing.runner`` (all four) or ``python -m src.parsing.runner --source docx``.
Paths come from ``default.yaml``. The exit code is 1 if any source stopped with an error.
"""

from __future__ import annotations

import argparse
import importlib

# Source name -> the runner module that handles it.
SOURCES = {
    "md": "src.parsing.md.md_runner",
    "docx": "src.parsing.docx.docx_runner",
    "pdf_pymupdf": "src.parsing.pdf.pymupdf_runner",
    "pdf_docling": "src.parsing.pdf.docling_runner",
}


def main(argv: list[str] | None = None) -> int:
    """Run the chosen source (or all four). Returns 1 if any of them failed, else 0."""
    parser = argparse.ArgumentParser(description="Parse the registered documents.")
    parser.add_argument("--source", choices=["all", *SOURCES], default="all", help="which source to parse")
    args = parser.parse_args(argv)

    chosen = list(SOURCES) if args.source == "all" else [args.source]
    code = 0
    for name in chosen:
        print(f"== {name} ==")
        # Import the runner only now, so the Markdown run does not load the PDF libraries.
        module = importlib.import_module(SOURCES[name])
        # A source that fails does not stop the others; the exit code remembers it.
        if module.main() != 0:
            code = 1
    return code


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
