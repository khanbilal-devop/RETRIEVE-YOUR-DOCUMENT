"""Checks the parsers on real documents of the dataset, against the parsed files in data/parsed.

The other parsing tests use small made-up files. These tests parse a few real documents again
(the first document of each company, for each source) and check that the result is the same as
the committed file in data/parsed. So a change to a parser that would change the published
output is caught here.

They need the dataset clone in data/dataset (git-ignored) and data/parsed, and are skipped
when either is missing.
"""

import json
from pathlib import Path

import pytest

from src.parsing.docx.docx_parser import parse_docx_file
from src.parsing.md.md_parser import parse_md_file
from src.parsing.pdf import docling_parser, pymupdf_parser

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "data" / "dataset" / "datasets"
REGISTRY_DIR = ROOT / "data" / "registry"
PARSED_DIR = ROOT / "data" / "parsed"

pytestmark = pytest.mark.skipif(
    not DATASET_DIR.is_dir() or not PARSED_DIR.is_dir() or not REGISTRY_DIR.is_dir(),
    reason="data/dataset, data/registry or data/parsed is not there",
)


def first_records(fmt):
    """The first registry record of each company for one format, as (company, record) pairs."""
    pairs = []
    if not REGISTRY_DIR.is_dir():
        return pairs
    for company_dir in sorted(p for p in REGISTRY_DIR.iterdir() if p.is_dir()):
        file = company_dir / fmt / "registry.jsonl"
        if file.is_file():
            lines = [line for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                pairs.append((company_dir.name, json.loads(lines[0])))
    return pairs


def committed_content(company, folder, record):
    """The content of the committed parsed file for this record."""
    file = PARSED_DIR / company / folder / f"{record['doc_key'][0]}.json"
    return json.loads(file.read_text(encoding="utf-8"))["content"]


@pytest.mark.parametrize("company, record", first_records("md"))
def test_markdown_parses_as_committed(company, record):
    assert parse_md_file(DATASET_DIR / record["path"]) == committed_content(company, "md", record)


@pytest.mark.parametrize("company, record", first_records("docx"))
def test_docx_parses_as_committed(company, record):
    assert parse_docx_file(DATASET_DIR / record["path"]) == committed_content(company, "docx", record)


@pytest.mark.parametrize("company, record", first_records("pdf"))
def test_pdf_with_pymupdf_parses_as_committed(company, record):
    content, _ = pymupdf_parser.parse_pdf_file(DATASET_DIR / record["path"])
    assert content == committed_content(company, "pdf/pymupdf", record)


# Docling is slow (it loads a layout model), so only one real PDF is checked with it.
@pytest.mark.parametrize("company, record", first_records("pdf")[:1])
def test_pdf_with_docling_parses_as_committed(company, record):
    content, _ = docling_parser.parse_pdf_file(DATASET_DIR / record["path"])
    assert content == committed_content(company, "pdf/docling", record)
