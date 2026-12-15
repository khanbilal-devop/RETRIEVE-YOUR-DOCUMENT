# Layer 2: parsing

Parsing reads each registered file and turns it into the same shape, whatever the format: a tree
of **sections** (one per heading), each holding typed **blocks** (paragraph, list, table ...).
Because every format gives the same shape, one set of chunking rules works for all of them, and
the formats can be compared fairly.

- **Input:** the registry (`output/registry/`, from layer 1) and the files it lists
  (`input/datasets/`).
- **Output:** `output/parsed/<Company>/<source>/<doc_key>.json`, one file per document.
- **Run:** `python -m src.parsing.runner` (all four sources) or
  `python -m src.parsing.runner --source md|docx|pdf_pymupdf|pdf_docling`.

---

## 1. Where it sits in the project

```
output/registry/  ──2 parse──▶  output/parsed/  ──3 chunk──▶  output/chunks/
```

```
src/parsing/
  runner.py            the command: picks the source(s) and runs their runner
  common.py            the steps all four runners share (read the registry, parse, save, print)
  md/                  md_parser.py (markdown-it-py), md_runner.py
  docx/                docx_parser.py (python-docx), docx_runner.py
  pdf/                 pymupdf_parser.py (PyMuPDF), pymupdf_runner.py,
                       docling_parser.py (Docling), docling_runner.py
  docs/                this file
tests/parsing/
  test_md_parser.py, test_docx_parser.py, test_pymupdf_parser.py, test_docling_parser.py
                       one file per parser: headings, lists, tables, quotes, links, odd input
  test_common.py, test_md_runner.py      the shared steps and the runners' errors
  test_parsing_on_real_data.py           real documents: the four sources agree on the structure
output/parsed/<Company>/
  md/, docx/, pdf/pymupdf/, pdf/docling/  one JSON file per document
```

A PDF is parsed twice, with two parsers, so we can measure which one serves the answers better.
That is why the PDF output has a folder per parser.

## 2. The process, step by step

Each runner does the same steps (they live in `common.py`, `run_source`):

1. **Read the registry** of its format for every company (`output/registry/<Company>/<format>/registry.jsonl`).
2. **Parse each file** with its parser, which returns the section tree. A PDF parser also returns
   the outline headings it could not find in the text.
3. **Check the result.** A file with no content at all is a problem, not a document.
4. **Save** the document as `{doc_id, doc_key, path, company, format, [parser], content}`. The
   file is written to a `.tmp` name first, then renamed.
5. **Report** `parsed N, problems M` and list each problem with its file.

## 3. How each parser finds the structure

| What | Markdown (`markdown-it-py`) | DOCX (`python-docx`) | PDF, PyMuPDF | PDF, Docling |
|---|---|---|---|---|
| Headings | `#` lines, and HTML `<h1>`–`<h6>` | Word styles "Heading 1", "Heading 2" ... | the PDF outline (bookmarks, levels 1 to 3), matched in reading order, plus single bold lines for deeper levels | the same outline and bold-line rule; Docling's own header labels are corrected |
| Lists | Markdown list items, with their depth | Word numbering (level = depth) and the "List Bullet"/"List Number" styles | lines starting with `•`, `–` or `1.`; indented lines continue the item | Docling's list items; indented lines continue the item |
| Tables | Markdown tables | Word tables (first row = header) | `find_tables()`; wrapped headers and tables split over pages are joined | Docling's cell grid with its header cells |
| Quotes | `>` lines | the "Block Text" style | (not found in PDFs) | (not found in PDFs) |
| Location | `line` | `position` (element number in the file) | `page` | `page` |

All four keep link addresses as `text (address)` and remove formatting marks (bold, italic).
Markdown also turns each `<details>` block into its own section, and treats a `---` line with
content after it as the start of an untitled section.

## 4. What a parsed document looks like

```json
{
  "doc_id": "e56b2536...bd1d", "doc_key": ["(upi) - zx bank asia"],
  "path": "ZX Bank/pdf/(UPI) – ZX Bank Asia.pdf", "company": "ZX Bank", "format": "pdf", "parser": "docling",
  "content": {
    "title": null, "level": 0, "location": null, "blocks": [],
    "sections": [
      {"title": "Unified Payments Interface (UPI) – ZX Bank Asia", "level": 1, "location": {"page": 1},
       "blocks": [{"type": "paragraph", "location": {"page": 1, "heading": "..."}, "text": "Unified Payments Interface (UPI) is ..."}],
       "sections": [ ... ]}
    ]
  }
}
```

- The top section has no title (level 0). It holds any text before the first heading.
- Block types: `heading` (only inside the parser), `paragraph`, `list` (`ordered`, `items` with
  `text` and `depth`), `table` (`header`, `rows`), `quote`, `code`, `html`.

## 5. Numbers on our data (the committed output)

| | md | docx | pdf/pymupdf | pdf/docling |
|---|---|---|---|---|
| documents | 234 | 236 | 236 | 236 |
| blocks | 3,281 | 3,179 | 3,826 | 3,348 |

PyMuPDF finds more blocks because its text blocks can split one paragraph into pieces. All four
find nearly the same headings (2,815 to 2,834), so the section paths agree across formats. The per-format differences, and how chunking deals with them, are in
`src/chunking/docs/rules_for_chunking.md`, section 11.

## 6. Errors and safe reruns

- A missing registry folder or an output folder that cannot be written prints `error: ...` and
  exits with code 1.
- One file that fails to parse never stops the run: it is listed as a problem with its reason,
  and the rest are parsed. The runner still exits with 0, because the problems are listed.
- With `--source all`, a source that fails does not stop the others; the exit code is 1 if any did.
- A rerun parses every file again and gives the same output, so it is safe to repeat.
- The Docling parser loads a model and is much slower than the others.
