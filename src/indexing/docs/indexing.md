# Layer 6: indexing

Indexing loads the saved vectors (layer 5) into two vector stores, so that retrieval (layer 7) can
ask "which chunks are closest to this question?" quickly. It makes no new vectors: it only reads
`output/embeddings/` and the chunks, and fills the stores.

- **Input:** `output/embeddings/<variant>/<source>/` (`vectors.npy`, `ids.json`), and the chunks in
  `output/enriched_chunks/` for each record's text and fields.
- **Output:** 12 collections: 8 in Chroma (`output/indexes/chroma_db/`) and 4 in Qdrant
  (`output/indexes/qdrant_storage/`). Both folders are git-ignored and can be rebuilt with the runner.
- **Run:** start both servers, then `python -m src.indexing.runner` (all stores and sources).

---

## 1. Where it sits in the project

```
output/embeddings/  ──6 index──▶  output/indexes/ (Chroma, Qdrant)  ──7 retrieve──▶  output/retrieval/
```

```
src/indexing/
  runner.py        the command: which stores and sources, the collection names, one failure does not stop the rest
  load_chroma.py   fill one Chroma collection (one vector per chunk)
  load_qdrant.py   fill one Qdrant collection (two vectors + a BM25 keyword index per chunk)
  docs/            this file
tests/indexing/
  test_indexing_runner.py       collection names, the load plan, which load each store uses, missing files, failures, exit code
  test_load_chroma.py           a Chroma load: metadata, records, batches, rebuild, and every stop (in-memory Chroma)
  test_load_qdrant.py           the Qdrant record: payload per format, keyword text, which chunks are read
  test_load_enriched.py         a Qdrant load: three indexes, keyword search, batches, rebuild, and every stop (in-memory Qdrant)
  test_indexes_on_real_data.py  the built stores hold exactly the committed vectors' chunks (skips if a store is not there)
output/indexes/              (git-ignored)
  chroma_db/       the Chroma store: chroma.sqlite3 holds the names and records; each folder named by an id is one collection's search index
  qdrant_storage/  the Qdrant store: collections/<name>/ for each of the 4 enriched collections
```

## 2. The collections

Every chunk type gets one collection per source. The Markdown collection has the plain name; the
others add `_docx`, `_pymupdf` or `_docling`.

| Chunk type | Store | Collections | Vectors in each record | Records per source (md, docx, pymupdf, docling) |
|---|---|---|---|---|
| Plain | Chroma | `plain_chunks`, `plain_chunks_docx`, `plain_chunks_pymupdf`, `plain_chunks_docling` | one: the chunk text (`plain_chunk`) | 2,916, 2,898, 3,174, 2,996 |
| With path | Chroma | `chunks_with_path`, `chunks_with_path_docx`, ... | one: path + text (`plain_chunk_with_path`) | same |
| Enriched | Qdrant | `enriched_chunks`, `enriched_chunks_docx`, ... | three, see below | same |

**Why two stores.** Chroma is simple and enough for one vector per chunk. The enriched chunk needs
several vectors in one record, including a sparse (keyword) one, and Qdrant supports that.

**The enriched record.** One Qdrant record per chunk holds three indexes side by side:

| Name | Kind | Built from |
|---|---|---|
| `text` | dense, 1,024 numbers, cosine | the chunk text (`output/embeddings/plain_chunk/<source>/`) |
| `summary_questions` | dense, 1,024 numbers, cosine | the summary and questions (`output/embeddings/summary_questions/<source>/`) |
| `keywords` | sparse, BM25 with IDF | the keywords and related words, made here with fastembed `Qdrant/bm25` (from `libraries/embedding_models/fastembed/`) |

So the keywords and related words are not a separate collection: they are a third index inside
each enriched record, and retrieval searches all three and fuses the results.

**What each record stores next to the vectors** (metadata in Chroma, payload in Qdrant): the chunk
id, the chunk text, company, path, doc_key, format, parser (for a PDF), the first and last line,
page or position, and the full list of locations. Chroma accepts only plain values, so there the
doc_key is joined into one text and the locations are saved as JSON text.

## 3. The process, step by step

`runner.py` makes a plan (store, collection, source, vector folders) and runs each load in turn:

1. **Check the vector files.** If `vectors.npy` or `ids.json` is missing, that load fails with
   "run python -m src.embedding.runner first".
2. **Read the vectors and ids**, and stop if their lengths differ. For Qdrant, the two vector sets
   must also list the chunks in the same order.
3. **Find each chunk by its id** in the enriched chunks, and stop if an id has no chunk.
4. **(Qdrant only) Make the keyword vectors** with BM25 from the keywords and related words.
   Qdrant ids must be numbers or UUIDs, so each chunk id becomes a fixed UUID (`uuid5`).
5. **Start clean:** delete the collection if it exists, then create it with cosine distance.
   This is what makes a second run give the same result instead of double data.
6. **Add the records** in batches (500 for Chroma, 200 for Qdrant).
7. **Check:** the store must hold as many records as were sent, and a search with the first
   vector must return the first chunk itself. Qdrant also prints the top 3 for a keyword question
   as a quick look at the BM25 index.

Errors are caught per collection: a server that is not running or a missing file is printed as
`error: <collection>: ...`, the other loads go on, and the exit code is 1.

Retrieval later adds one thing to each Qdrant collection: an index on the `company` field, so a
search can stay inside the question's own company.

## 4. Running it

```bash
chroma run --path output/indexes/chroma_db --port 8000
docker start qdrant
python -m src.indexing.runner                                 # both stores, all 4 sources
python -m src.indexing.runner --store chroma --source docx    # one store, one source
```

The first time, create the Qdrant container with the store folder mounted:
`docker run -d --name qdrant -p 6333:6333 -v "$PWD/output/indexes/qdrant_storage":/qdrant/storage qdrant/qdrant`.
A container made before the folder moved still points at the old `data/qdrant_storage`; remove it
(`docker rm qdrant`) and create it again with this command.

The stores are found at `localhost:8000` (Chroma) and `http://localhost:6333` (Qdrant) unless
`CHROMA_HOST`, `CHROMA_PORT` and `QDRANT_URL` say otherwise; the pipeline in Docker sets them to its
own `chroma` and `qdrant` containers (`docker-compose.yml`), which start empty and are filled by the
run's own indexing step.

## 5. Tests

`pytest tests/indexing` (60 tests) needs no server for the load tests: Chroma and Qdrant are swapped
for their in-memory versions, and the BM25 model for a small word counter. They cover the normal
load and each way it can stop: ids and vectors of different lengths, an id with no chunk, Qdrant's
two vector sets in a different order, a missing file, and a count that does not match.

`test_indexes_on_real_data.py` checks the real stores in `output/indexes/`: Chroma has its 8
collections, each holding exactly the chunk ids in `ids.json` (read from a copy, so the store is
never changed); each Qdrant collection has every chunk, two 1,024-number cosine vectors and the
BM25 index. The Qdrant part reads the running server and skips when it is not running.

Not tested: `load_bm25_model`, which loads the real fastembed files.
