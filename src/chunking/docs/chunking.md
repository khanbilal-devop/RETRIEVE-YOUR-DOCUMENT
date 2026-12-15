# Layer 3: chunking

Chunking cuts every parsed document into **chunks**, the pieces we search and give to the
answering model. This file explains the process and the folder. The rules themselves (when blocks
are joined, how lists and tables become text, the size limit) are in
[rules_for_chunking.md](rules_for_chunking.md): change that file first if a rule changes.

- **Input:** `output/parsed/<Company>/<source>/*.json`, from layer 2.
- **Output:** `output/chunks/<Company>/<source>/<doc_key>.json`, one list of chunks per document.
- **Run:** `python -m src.chunking.runner` (all four sources; paths from `default.yaml`).

---

## 1. Where it sits in the project

```
output/parsed/  ──3 chunk──▶  output/chunks/  ──4 enrich──▶  output/enriched_chunks/  ──5 embed──▶ ...
```

```
src/chunking/
  chunk_builder.py       the rules: check_document() and build_chunks()
  runner.py              the command: reads every parsed file, builds its chunks, saves them
  docs/
    chunking.md          this file (process and folder)
    rules_for_chunking.md   the rules, with examples and the numbers per format
tests/chunking/
  test_chunk_builder.py      each rule on small made-up documents
  test_chunking_errors.py    bad input: missing fields, unknown block types, broken tables
  test_chunking_runner.py    the runner: sources, skipped files, exit codes
  test_chunks_on_real_data.py   a fresh run gives the committed chunks; the token ceiling per source
output/chunks/<Company>/
  md/, docx/, pdf/pymupdf/, pdf/docling/   one JSON file per document
```

## 2. The process, step by step

For each of the four sources (`md`, `docx`, `pdf/pymupdf`, `pdf/docling`) and each parsed file:

1. **Read and check the document.** `check_document` makes sure the fields and every block are
   what the rules expect. A problem is reported with its place, for example
   `Acme/guide > Prices, block 1: unknown block type 'picture'`, and the file is skipped.
2. **Flatten the tree.** Walk the sections in reading order. Every block becomes its own chunk
   and gets its **path**: the section titles above it, joined with ` > `.
3. **Merge neighbours**, in this order (rules 4 to 6):
   - a paragraph ending with `:` takes the one block below it (colon rule);
   - a note (`Note:`, `Disclaimer:`, `Important:`) or a quote joins the chunk above it;
   - a chunk still under 10 words takes the next chunks until it has 10 words; if it is the
     last in its section, it joins the chunk above instead (small rule).
   Merging only happens between neighbours in the same section. The one exception is a quote
   that opens an untitled section after a `---` line: it may join the chunk above.
4. **Write the text.** Paragraphs as they are; list items one per line with `- ` or `1. ` and
   their indent; each table row as `- Header: value | Header: value`.
5. **Fill in the fields** (section 3 below) and **save** the list. The file is written to a `.tmp`
   name first, then renamed.
6. **Report** `chunked N documents, problems M`.

The same rules run on every source. There is no rule per format, on purpose: the project compares
formats, and a rule per format would mix the effect of the format with the effect of the rule.

## 3. What a chunk looks like

```json
{
  "id": "e56b2536...bd1d_docling_1",
  "text": "Unified Payments Interface (UPI) is a real-time payment system ...",
  "path": "Unified Payments Interface (UPI) – ZX Bank Asia",
  "doc_key": ["(upi) - zx bank asia"],
  "company": "ZX Bank",
  "format": "pdf",
  "parser": "docling",
  "locations": [{"page": 1, "heading": "Unified Payments Interface (UPI) – ZX Bank Asia"}]
}
```

- `id`: `<doc_id>_<number>`, counting from 1 in reading order. A PDF chunk has the parser in it
  (`<doc_id>_pymupdf_3`, `<doc_id>_docling_3`), because the same PDF is chunked twice.
- `path` is stored on its own. Layer 5 adds it in front of the text for the "with path" variant;
  there is no separate file for that.
- `locations`: one per block in the chunk (a line, a position or a page, plus the heading above),
  so an answer can point back to where the text is.

## 4. Numbers on our data (the committed output)

| | md | docx | pdf/pymupdf | pdf/docling |
|---|---|---|---|---|
| documents | 234 | 236 | 236 | 236 |
| chunks | 2,916 | 2,898 | 3,174 | 2,996 |
| median words per chunk | 33 | 33 | 30 | 32 |
| largest chunk (words) | 527 | 527 | 1,051 | 563 |

11,984 chunks in all. Every chunk's text stays under about 1,200 BGE-M3 tokens (rule 7), except 6
PyMuPDF chunks (long tables, up to about 2,700 tokens); a test marks this as a known failure.

## 5. Errors and safe reruns

- A missing parsed folder prints `error: ...` and exits with code 1.
- A parsed file that is not valid JSON, or that fails the checks, is reported with its reason and
  skipped. The run goes on, and the exit code is 1 so a script can tell.
- A rerun builds the same chunks again; a test checks that a fresh run gives the committed files
  exactly.
- `SAMPLE_FILES` in `runner.py` is a leftover from the first trials: it is `None`, so every
  document is chunked.
