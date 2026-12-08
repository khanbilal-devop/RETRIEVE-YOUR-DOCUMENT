"""Parse the PDF files in the registry with PyMuPDF and save each one as a JSON file.

For each company it reads ``<registry>/<company>/pdf/registry.jsonl``, parses every listed file
with ``parse_pdf_file`` and writes ``<parsed>/<company>/pdf/pymupdf/<doc_key>.json``.
A saved document is ``{"doc_id", "doc_key", "path", "company", "format", "parser", "content"}``,
where ``content`` is the file nested into sections (see ``pymupdf_parser``).
The folder ``pymupdf`` keeps these files apart from the ones another PDF parser will write.

Run: ``python -m parsing.src.pdf.pymupdf_runner`` (paths come from ``default.yaml``).
"""

from __future__ import annotations

import json
from pathlib import Path

from config.src.config import load_config, path_setting
from config.src.constants import DATASET_DIR, PARSED_DIR, REGISTRY_DIR
from parsing.src.pdf.pymupdf_parser import parse_pdf_file
from parsing.src.runner import count_blocks

# The format and the parser this runner handles. Used in folder names.
FORMAT = "pdf"
PARSER = "pymupdf"


def read_records(registry_dir: Path, company: str) -> list[dict]:
    """Registry records of one company's PDF files."""
    # The registry file for this company, for example registry/Aventro Motors/pdf/registry.jsonl.
    file = registry_dir / company / FORMAT / "registry.jsonl"
    # Each line of the file is one JSON record. Turn every non-empty line into a dict.
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_document(parsed_dir: Path, document: dict) -> Path:
    """Write one parsed document as JSON and return where it went."""
    # Where it goes: parsed/<company>/pdf/pymupdf/<doc_key>.json (the first doc_key)
    out = parsed_dir / document["company"] / FORMAT / PARSER / f"{document['doc_key'][0]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)  # create the folders if they are missing
    # Write to a temporary name first, then rename. A crash can then never leave a half-written file.
    temporary = out.with_name(out.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(document, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(out)
    return out


def run(dataset_dir: Path, registry_dir: Path, parsed_dir: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    """Parse every PDF in the registry. Returns what was saved and what went wrong."""
    if not registry_dir.is_dir():
        raise NotADirectoryError(f"registry folder not found: {registry_dir}")

    saved: list[tuple[Path, int]] = []  # (where it was saved, how many blocks)
    problems: list[str] = []  # one message per problem

    # Company folders in the registry that have a PDF registry file.
    companies = sorted(p.name for p in registry_dir.iterdir() if (p / FORMAT / "registry.jsonl").is_file())

    for company in companies:
        for record in read_records(registry_dir, company):
            try:
                # Open the real file (dataset folder + the path from the registry) and parse it.
                content, missed = parse_pdf_file(dataset_dir / record["path"])
                if not content["blocks"] and not content["sections"]:
                    raise ValueError("no content found")
            except Exception as error:  # one bad file must not stop the run
                problems.append(f"{record['path']}: {error}")
                continue
            # A heading of the PDF's outline that we did not find in the text is worth a look.
            if missed:
                problems.append(f"{record['path']}: outline entries not found in the text: {missed}")
            # The parsed document: the registry details plus the content (the sections).
            document = {
                "doc_id": record["doc_id"],
                "doc_key": record["doc_key"],
                "path": record["path"],
                "company": company,
                "format": FORMAT,
                "parser": PARSER,
                "content": content,
            }
            saved.append((save_document(parsed_dir, document), count_blocks(content)))
    return saved, problems


def main() -> int:
    # Read default.yaml, then turn the three folder settings into full paths.
    config = load_config()
    dataset_dir = path_setting(config, DATASET_DIR)
    registry_dir = path_setting(config, REGISTRY_DIR)
    parsed_dir = path_setting(config, PARSED_DIR)
    # Do the work: read the registry, parse the files, save the results.
    saved, problems = run(dataset_dir, registry_dir, parsed_dir)

    # Print what happened.
    for out, count in saved:
        print(f"saved {out} ({count} blocks)")
    print(f"parsed {len(saved)}, problems {len(problems)}")
    for message in problems:
        print(f"  problem: {message}")
    return 0


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
