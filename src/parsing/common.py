"""Shared steps of the four parsing runners (Markdown, DOCX, PDF with PyMuPDF, PDF with Docling).

Every runner does the same job: read one registry file per company, parse each listed file,
and save one JSON file per document. Only the parser, the format and the output folder differ,
so those are the arguments of ``run_source``. The runners themselves stay a few lines long.

A saved document is ``{"doc_id", "doc_key", "path", "company", "format", ["parser",] "content"}``,
where ``content`` is the file nested into sections.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

from src.config.config import path_setting
from src.config.constants import DATASET_DIR, PARSED_DIR, REGISTRY_DIR


def count_blocks(section: dict) -> int:
    """Blocks in a section and in every section below it."""
    return len(section["blocks"]) + sum(count_blocks(child) for child in section["sections"])


def read_records(registry_dir: Path, company: str, fmt: str) -> list[dict]:
    """Registry records of one company's files of one format."""
    # The registry file for this company, for example registry/Aventro Motors/pdf/registry.jsonl.
    file = registry_dir / company / fmt / "registry.jsonl"
    # Each line of the file is one JSON record. Turn every non-empty line into a dict.
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_document(parsed_dir: Path, document: dict) -> Path:
    """Write one parsed document as JSON and return where it went."""
    # Where it goes: parsed/<company>/<format>[/<parser>]/<doc_key>.json (the first doc_key).
    # Only PDF has a parser folder, because two parsers read the same PDFs.
    folder = parsed_dir / document["company"] / document["format"]
    if "parser" in document:
        folder = folder / document["parser"]
    out = folder / f"{document['doc_key'][0]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)  # create the folders if they are missing
    # Write to a temporary name first, then rename. A crash can then never leave a half-written file.
    temporary = out.with_name(out.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        # ensure_ascii=False keeps characters like the dash as they are. indent=2 makes it easy to read.
        json.dump(document, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(out)
    return out


def run_source(
    dataset_dir: Path,
    registry_dir: Path,
    parsed_dir: Path,
    fmt: str,
    parse: Callable[[Path], tuple[dict, list[str]]],
    parser: str | None = None,
    choose: Callable[[str, list[dict]], tuple[list[dict], list[str]]] | None = None,
    check_companies: Callable[[list[str]], list[str]] | None = None,
) -> tuple[list[tuple[Path, int]], list[str]]:
    """Parse every file of one format in the registry. Returns what was saved and what went wrong.

    ``parse`` takes a file path and returns ``(content, missed)``: the nested sections and a list
    of outline entries it could not find (empty for formats without an outline).
    ``choose`` and ``check_companies`` are optional hooks that limit the run to chosen files.
    """
    if not registry_dir.is_dir():
        raise NotADirectoryError(f"registry folder not found: {registry_dir}")

    saved: list[tuple[Path, int]] = []  # (where it was saved, how many blocks)
    problems: list[str] = []  # one message per problem

    # Company folders in the registry that have a registry file for this format.
    companies = sorted(p.name for p in registry_dir.iterdir() if (p / fmt / "registry.jsonl").is_file())
    if check_companies is not None:
        problems.extend(check_companies(companies))

    for company in companies:
        records = read_records(registry_dir, company, fmt)
        if choose is not None:
            records, warnings = choose(company, records)
            problems.extend(warnings)
        for record in records:
            try:
                # Open the real file (dataset folder + the path from the registry) and parse it.
                content, missed = parse(dataset_dir / record["path"])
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
                "format": fmt,
            }
            if parser is not None:
                document["parser"] = parser
            document["content"] = content
            saved.append((save_document(parsed_dir, document), count_blocks(content)))
    return saved, problems


def run_and_print(run: Callable[[Path, Path, Path], tuple[list, list[str]]], config: dict) -> int:
    """Read the three folders from the config, call ``run``, print a summary. Returns the exit code."""
    dataset_dir = path_setting(config, DATASET_DIR)
    registry_dir = path_setting(config, REGISTRY_DIR)
    parsed_dir = path_setting(config, PARSED_DIR)
    # A missing registry folder or an unwritable output folder is a clear message and exit code 1, not a crash.
    try:
        saved, problems = run(dataset_dir, registry_dir, parsed_dir)
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    # Print what happened.
    for out, count in saved:
        print(f"saved {out} ({count} blocks)")
    print(f"parsed {len(saved)}, problems {len(problems)}")
    for message in problems:
        print(f"  problem: {message}")
    return 0
