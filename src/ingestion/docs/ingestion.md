# Layer 1: ingestion

Ingestion makes a list of every document before any content is read. Each file gets a stable id
and a clean name, and every file we cannot use is written down with the reason. Later layers read
only this list, never the dataset folder directly.

- **Input:** the dataset, `input/datasets/<Company>/<format>/...` (a clone of RAG-Multi-Corpus,
  git-ignored). The path is `dataset_dir` in `default.yaml`.
- **Output:** `output/registry/` (the path is `registry_dir` in `default.yaml`).
- **Run:** `python -m src.ingestion.runner` from the repo root.

---

## 1. Where it sits in the project

```
input/datasets/  ──1 ingest──▶  output/registry/  ──2 parse──▶  output/parsed/  ──3 chunk──▶ ...
```

```
src/ingestion/
  ingest.py      the logic: ingest() and its helpers (name, format, id)
  runner.py      the command: reads the paths from default.yaml, calls ingest(), prints a summary
  docs/          this file
tests/ingestion/
  test_ingest.py names, format checks, duplicates, rejects, and the runner's errors
output/registry/<Company>/
  md/registry.jsonl, docx/registry.jsonl, pdf/registry.jsonl   one per format
  rejected.jsonl                                               the files we skipped, with the reason
```

## 2. The process, step by step

For every company folder, and every file in it (sorted, so the order is the same on every run):

1. **Skip system files.** `.DS_Store`, `Thumbs.db`, `desktop.ini`, and files starting with `._`
   or `~$` are rejected as `system file`.
2. **Skip empty files** (`empty file`).
3. **Check the real format from the bytes**, not from the extension:
   - PDF: the file starts with `%PDF-`.
   - DOCX: a zip file that holds `word/document.xml`.
   - Markdown: has no signature, so a text file (no zero bytes) counts as Markdown only when its
     extension is `.md`.
   - Anything else (CSV, PPTX, HTML) is rejected as `unsupported type`.
4. **Give it an id.** `doc_id` is the SHA-256 of the file's bytes. The same bytes always give the
   same id, on any machine.
5. **Give it a clean name.** `doc_key` is the file name, normalized:
   - `#UXXXX` escapes left by unzipping (for example the en dash) are turned back into characters;
   - every kind of dash becomes `-`;
   - spaces are collapsed, the name is lower case, and the extension is dropped.

   So `(UPI) – ZX Bank Asia.md` becomes `(upi) - zx bank asia`. The benchmark's questions cite
   files by name, and this is how we match them.
6. **Handle duplicates.** Two files of one company and format with the same bytes are one
   document: the second is rejected as `duplicate of <first>`, and its name is added to the
   first record's `doc_key` list, so a citation of either name still matches.
7. **Handle name clashes.** Two different files with the same clean name get `_2`, `_3` ... on
   the second and later ones.
8. **Write the registries.** One `registry.jsonl` per company and format, plus `rejected.jsonl`
   per company. Each file is written to a `.tmp` name first and then renamed, so a crash never
   leaves half a file.

A file that sits in a folder named after another format (a PDF in `docx/`) is still registered
under its real format, and the runner reports how many there were.

## 3. What a record looks like

```json
{"doc_id": "a7ec618b...244c", "doc_key": ["(upi) - zx bank asia"], "path": "ZX Bank/md/(UPI) – ZX Bank Asia.md"}
```

- `doc_id`: SHA-256 of the bytes. Later layers build chunk ids from it (`<doc_id>_1`, `_2` ...).
- `doc_key`: a list, because a duplicate adds its name. The first name is the file name used
  by every later layer (`output/parsed/.../<doc_key>.json`).
- `path`: relative to the dataset folder.
- The format is not in the record: it is the name of the registry's folder.

## 4. Numbers on our data (the committed registry)

| Company | md | docx | pdf |
|---|---|---|---|
| Aventro Motors | 50 | 50 | 50 |
| Cendara University | 40 | 40 | 40 |
| CloudWay-24 | 37 | 37 | 37 |
| Velvera Technologies | 38 | 38 | 38 |
| ZX Bank | 69 | 71 | 71 |
| **All** | **234** | **236** | **236** |

706 files registered. 12 rejected: 9 `.DS_Store` files, 1 CSV (`unsupported type`) and 2
Markdown duplicates in ZX Bank (which is why ZX Bank has 69 Markdown files and 71 of the others).

The dataset clone on this machine no longer has its `.DS_Store` files, so a fresh run rejects 3
instead of 12. The 706 registered files are the same.

## 5. Errors and safe reruns

- A missing or unreadable dataset folder, or a registry folder that cannot be written, prints
  `error: ...` and exits with code 1. A dataset folder with no files at all also exits with 1,
  because it is almost always a wrong path.
- One unreadable file never stops the run: it is rejected as `unreadable: <reason>`.
- A rerun writes the same registry again (same order, same ids), so it is safe to repeat.
