"""Parse the Markdown files in the registry and save each one as a JSON file.

For each company it reads ``<registry>/<company>/md/registry.jsonl``, parses every listed
file with ``parse_md_file``, and writes ``<parsed>/<company>/md/<doc_key>.json``.
The file is named after the first ``doc_key``, so it is easy to find by document name.
The steps shared with the other runners are in ``src/parsing/common.py``.

Run: ``python -m src.parsing.md.md_runner`` (paths come from ``default.yaml``).
"""

from __future__ import annotations

from pathlib import Path

from src.config.config import load_config
from src.ingestion.ingest import matches
from src.parsing.common import run_and_print, run_source
from src.parsing.md.md_parser import parse_md_file

# The format this runner handles. Used in file names and folder names.
FORMAT = "md"

# TEMPORARY: while we test, only these files are parsed. Add more companies and
# files as needed. Set it to None to parse every Markdown file in the registry,
# then delete it.
SAMPLE_FILES: dict[str, list[str]] | None = None


def select_records(company: str, records: list[dict]) -> list[dict]:
    """Keep only the sample files, unless SAMPLE_FILES is None."""
    # None means "no test list", so keep every record.
    if SAMPLE_FILES is None:
        return records
    # The file names we want for this company (an empty list if the company is not in the test list).
    wanted = SAMPLE_FILES.get(company, [])
    # Keep a record if any wanted name matches one of its doc_key names.
    return [r for r in records if any(matches(name, r["doc_key"]) for name in wanted)]


def choose(company: str, records: list[dict]) -> tuple[list[dict], list[str]]:
    """Apply the test list to one company. Also warn about a listed file that is not in the registry."""
    chosen = select_records(company, records)
    warnings = [
        f"{company}/{name}: not in the registry"
        for name in (SAMPLE_FILES or {}).get(company, [])
        if not any(matches(name, r["doc_key"]) for r in chosen)
    ]
    return chosen, warnings


def check_companies(companies: list[str]) -> list[str]:
    """Warn if the test list names a company that is not in the registry."""
    return [f"{company}: not in the registry" for company in SAMPLE_FILES or {} if company not in companies]


def parse(path: Path) -> tuple[dict, list[str]]:
    """Parse one Markdown file. Markdown has no outline, so nothing is ever missed."""
    return parse_md_file(path), []


def run(dataset_dir: Path, registry_dir: Path, parsed_dir: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    """Parse the chosen Markdown files. Returns what was saved and what went wrong."""
    return run_source(
        dataset_dir, registry_dir, parsed_dir, FORMAT, parse, choose=choose, check_companies=check_companies
    )


def main() -> int:
    """The command-line entry point. Returns 0 when the run finished (problems are printed), 1 if it could not run."""
    # Read default.yaml, run, and print what happened.
    return run_and_print(run, load_config())


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
