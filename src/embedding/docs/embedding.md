# Layer 5: embedding

Embedding turns each chunk into a **vector**: 1,024 numbers that stand for its meaning, so that
a question and a chunk about the same thing end up close together. This layer only makes and saves
the vectors. Loading them into the vector stores is layer 6 (`src/indexing/`).

- **Input:** `output/enriched_chunks/<Company>/<source>/*.json`, from layer 4. These files hold
  every original chunk field plus the `enrichment` block, so all variants can be built from them.
- **Output:** `output/embeddings/<variant>/<source>/` with `vectors.npy`, `ids.json`, `info.json`.
- **Model:** BAAI/bge-m3 at commit `5617a9f` (`MODEL_REVISION`), from `libraries/embedding_models/`
  (downloaded once by `python -m src.pipeline.prepare models`, git-ignored).
- **Run:** `python -m src.embedding.runner` (all sources and variants).

---

## 1. Where it sits in the project

```
output/enriched_chunks/  ──5 embed──▶  output/embeddings/  ──6 index──▶  Chroma, Qdrant  ──7 retrieve──▶ ...
```

```
src/embedding/
  embed_chunks.py   read the chunks, build the text of each variant, embed, save
  runner.py         the command: which sources and variants, skip finished ones, one model load
  docs/             this file
tests/embedding/
  test_embed_chunks.py          the text of each variant, the chunk's place, saving vectors with a stand-in model,
                                a text over the token limit, and how the model is loaded
  test_embedding_runner.py      the runner and the folder layout, without loading the model
  test_vectors_on_real_data.py  the committed vectors match the committed chunks
output/embeddings/
  plain_chunk/            md/  docx/  pymupdf/  docling/
  plain_chunk_with_path/  md/  docx/  pymupdf/  docling/
  summary_questions/      md/  docx/  pymupdf/  docling/
libraries/embedding_models/   BGE-M3 (and the reranker and BM25 used by layers 6 and 7)
```

Every source has the same layout, so code and people find any vector set the same way.

## 2. The three variants

The chunk is the same; only the text we give the model changes. This is how the project tests
whether the heading path and the enrichment help search.

| Variant | Folder | Text that is embedded | Used for |
|---|---|---|---|
| `plain` | `plain_chunk` | the chunk text | the "plain" chunk type (Chroma), and the `text` vector of the enriched search (Qdrant) |
| `with_path` | `plain_chunk_with_path` | the path, a new line, then the text | the "with path" chunk type (Chroma) |
| `summary_questions` | `summary_questions` | the summary, then each question on its own line | the second vector of the enriched search (Qdrant) |

The keywords and related words are not embedded: layer 6 puts them in a BM25 keyword index.
(`embed_chunks.py` can also build an `enriched` text with every field; it is kept for trials and
no vectors of it are saved.)

## 3. The process, step by step

For each source and variant chosen:

1. **Skip it if it is done:** a folder that already has `vectors.npy` is left alone, unless
   `--force` is given.
2. **Read the chunks** of the source, file by file in sorted order, so the order is the same on
   every run.
3. **Build the text** of each chunk for the variant (section 2).
4. **Check the length.** Every text is counted with the model's own tokenizer. If one is longer
   than the model can read (8,192 tokens), the run stops instead of cutting it silently.
5. **Embed** in batches of 16, and scale every vector to length 1 (so cosine closeness is a
   plain dot product). On a Mac the GPU (`mps`) is used if it is there.
6. **Save** three files:
   - `vectors.npy`: one row of 1,024 numbers per chunk;
   - `ids.json`: the chunk ids, in the same order as the rows;
   - `info.json`: the variant, source, model, number of chunks, the longest text in tokens, and
     how long it took.

The model is loaded once per run and used for every source and variant.

## 4. Numbers on our data (the committed vectors)

| Variant | md | docx | pdf/pymupdf | pdf/docling |
|---|---|---|---|---|
| vectors (= chunks) | 2,916 | 2,898 | 3,174 | 2,996 |
| longest text, plain (tokens) | 1,118 | 1,118 | 2,712 | 1,077 |
| longest text, with path | 1,125 | 1,125 | 2,717 | 1,093 |
| longest text, summary + questions | 181 | 190 | 197 | 190 |

12 vector sets, about 1 to 3 minutes each on a laptop. All texts fit the model; the long
PyMuPDF ones are the tables noted in the chunking rules (rule 7).

## 5. Run it

```bash
python -m src.embedding.runner                                    # everything that is missing
python -m src.embedding.runner --source pdf/docling --variant plain   # one set
python -m src.embedding.runner --force                            # make them all again
python -m src.embedding.runner --limit 20                         # quick try on 20 chunks, temporary folder
```

## 6. Errors and safe reruns

- Finished sets are skipped, so a rerun only does what is missing. `--limit` saves to a temporary
  folder and never touches the real vectors.
- A source with no chunks, or a text longer than the model can read, is reported as
  `error: <variant> / <source>: <reason>`. The other sets still run, and the exit code is 1.
- A wrong `--source` or `--variant` prints the usage and the allowed values.
- `tests/embedding/test_vectors_on_real_data.py` checks every committed set: one vector per
  chunk in the same order, 1,024 numbers, length 1, and `info.json` agrees.
