"""Build chunks for parsed documents and save them, one JSON file per document.

It chunks four sources of parsed files, each in its own folder under a company:
``md``, ``docx``, ``pdf/pymupdf`` and ``pdf/docling``. For each one it reads
``<parsed>/<company>/<source>/*.json``, builds the chunks of each document with ``build_chunks``,
and writes ``<chunks>/<company>/<source>/<doc_key>.json``. The file holds a list of chunks, in
reading order. All sources use the same chunking rules, so their chunks can be compared.

A parsed file that cannot be read or chunked (broken JSON, a missing field) is reported with the
reason and skipped; the run goes on. ``main`` then exits with code 1, so a script can tell.
A missing parsed folder is a clear error message and exit code 1, not a crash.

Run: ``python -m src.chunking.runner`` (paths come from ``default.yaml``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.chunking.chunk_builder import build_chunks
from src.config.config import load_config, path_setting
from src.config.constants import CHUNKS_DIR, PARSED_DIR

# The parsed sources this runner chunks: the folder under each company. A PDF has one folder
# per parser, because we parse it twice to compare the two parsers.
SOURCES = ["md", "docx", "pdf/pymupdf", "pdf/docling"]

# TEMPORARY: while we look at the first results, only these documents are chunked.
# Each entry is a company and the doc_key names of its documents. Set it to None to
# chunk every document, then delete it.
SAMPLE_FILES: dict[str, list[str]] | None = None


def save_chunks(path: Path, chunks: list[dict]) -> None:
    """Write the chunks of one document as a JSON list."""
    path.parent.mkdir(parents=True, exist_ok=True)  # create the folders if they are missing
    # Write to a temporary name first, then rename, so a crash never leaves a half-written file.
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        # ensure_ascii=False keeps characters like the dash as they are. indent=2 makes it easy to read.
        json.dump(chunks, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def is_wanted(company: str, doc_key: str) -> bool:
    """True if this document should be chunked (always, unless SAMPLE_FILES limits it)."""
    return SAMPLE_FILES is None or doc_key in SAMPLE_FILES.get(company, [])


def run(
    parsed_dir: Path, chunks_dir: Path, sources: list[str] = SOURCES
) -> tuple[list[tuple[Path, int]], list[str]]:
    """Chunk the chosen documents of every source.

    Returns where each file went with how many chunks it holds, and one message per file that failed.
    """
    if not parsed_dir.is_dir():
        raise NotADirectoryError(f"parsed folder not found: {parsed_dir}")

    saved = []
    problems = []  # one message per file that could not be chunked
    for company_dir in sorted(p for p in parsed_dir.iterdir() if p.is_dir()):
        for source in sources:
            folder = company_dir / source    # for example parsed/Acme/pdf/docling
            if not folder.is_dir():
                continue
            for file in sorted(folder.glob("*.json")):
                if not is_wanted(company_dir.name, file.stem):
                    continue
                try:
                    with open(file, encoding="utf-8") as handle:
                        chunks = build_chunks(json.load(handle))
                except json.JSONDecodeError as error:
                    problems.append(f"{file}: not valid JSON ({error})")
                    continue
                except (ValueError, KeyError, TypeError) as error:  # one bad file must not stop the run
                    problems.append(f"{file}: {error}")
                    continue
                # The chunks go to the same place under chunks/ as the parsed file under parsed/.
                out = chunks_dir / company_dir.name / source / file.name
                save_chunks(out, chunks)
                saved.append((out, len(chunks)))
    return saved, problems


def main() -> int:
    """The command-line entry point. Returns 0, or 1 if the parsed folder is missing or any file failed."""
    # Read default.yaml, then turn the two folder settings into full paths.
    config = load_config()
    parsed_dir = path_setting(config, PARSED_DIR)
    chunks_dir = path_setting(config, CHUNKS_DIR)
    try:
        saved, problems = run(parsed_dir, chunks_dir)
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    for out, count in saved:
        print(f"saved {out} ({count} chunks)")
    # How many documents and chunks each source gave.
    for source in SOURCES:
        counts = [count for out, count in saved if out.parent.relative_to(chunks_dir).as_posix().endswith(source)]
        print(f"{source}: {len(counts)} documents, {sum(counts)} chunks")
    print(f"chunked {len(saved)} documents, problems {len(problems)}")
    for message in problems:
        print(f"  problem: {message}")
    # Any file that could not be chunked makes the run count as failed.
    return 1 if problems else 0


# True only when the file is started directly (python -m ...), not when another file imports it.
if __name__ == "__main__":
    raise SystemExit(main())
