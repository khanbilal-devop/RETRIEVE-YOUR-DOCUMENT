"""Full runs of the retrieval steps, without a server or a model.

- Chroma and Qdrant are swapped for their in-memory versions, filled with a few made-up chunks.
- BGE-M3 is swapped for a stand-in that gives each question a chosen vector; BM25 for a word counter.
- The reranker is swapped for a stand-in score, except in the score_pairs tests, which use a tiny fake model.
- Every file is written to a temporary folder, so these tests never touch output/retrieval/.
"""

import json
import os
import sys
import zlib
from types import ModuleType, SimpleNamespace

import chromadb
import numpy as np
import pytest
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, SparseVector, SparseVectorParams, VectorParams

from src.retrieval import common
from src.retrieval.enriched import rerank_top5, retrieve_top50


# ---- helpers used by the tests ---------------------------------------------


def write_questions(folder, rows, header=("company", "type", "question", "supporting_facts")):
    """A small question file in the benchmark's format (with the BOM the real file has)."""
    lines = [",".join(header)] + rows
    file = folder / "questions.csv"
    file.write_text("﻿" + "\n".join(lines) + "\n", encoding="utf-8")
    return file


def question(qid, company, text):
    return {"id": qid, "company": company, "type": "simple", "question": text, "supporting_facts": ["a fact"]}


def unit(*numbers):
    """A vector of length 1."""
    vector = np.array(numbers, dtype=np.float32)
    return vector / np.linalg.norm(vector)


class FakeModel:
    """Stand-in for BGE-M3: each question text maps to a chosen vector. Records that it was used."""

    def __init__(self, vectors):
        self.vectors = vectors
        self.used = False

    def encode(self, texts, batch_size, normalize_embeddings):
        self.used = True
        return np.array([self.vectors[text] for text in texts])


def word_counts(text):
    """Stand-in for a BM25 vector: one index per word, each with value 1."""
    words = sorted(set(text.lower().split()))
    return SimpleNamespace(indices=np.array([zlib.crc32(w.encode()) % 100000 for w in words]),
                           values=np.ones(len(words), dtype=np.float32))


class FakeBM25:
    def query_embed(self, text):
        return [word_counts(text)]


@pytest.fixture
def out_dir(monkeypatch, tmp_path):
    """Send every retrieval file to a temporary folder."""
    monkeypatch.setattr(common, "path_setting", lambda config, key: tmp_path / "retrieval")
    return tmp_path / "retrieval"


def saved(out_dir, folder, name):
    return json.loads((out_dir / folder / name).read_text(encoding="utf-8"))


# ============================================================================
# GROUP 1: reading the questions
# ============================================================================


def test_questions_get_ids_their_facts_and_a_repeat_is_kept_once(tmp_path):
    file = write_questions(tmp_path, [
        'Acme,simple,How do I log in?,"[""Use the portal.""]"',
        'Acme,simple,How do I log in?,"[""Use the portal.""]"',          # the same question again
        'Beta,multi,What is the fee?,"[""Ten dollars."", ""Paid monthly.""]"',
    ])
    questions = common.read_questions(file)
    assert [q["id"] for q in questions] == ["q0001", "q0002"]
    assert questions[0]["company"] == "Acme"                            # the BOM is not part of the name
    assert questions[1]["supporting_facts"] == ["Ten dollars.", "Paid monthly."]


def test_the_same_question_for_two_companies_is_kept_twice(tmp_path):
    file = write_questions(tmp_path, ['Acme,simple,Who?,"[]"', 'Beta,simple,Who?,"[]"'])
    assert len(common.read_questions(file)) == 2


def test_question_limit_keeps_the_first_questions(tmp_path, monkeypatch):
    # The pipeline sets QUESTION_LIMIT for a shorter run.
    file = write_questions(tmp_path, ['Acme,simple,One?,"[]"', 'Acme,simple,Two?,"[]"', 'Acme,simple,Three?,"[]"'])
    monkeypatch.setenv("QUESTION_LIMIT", "2")
    assert [q["question"] for q in common.read_questions(file)] == ["One?", "Two?"]


@pytest.mark.parametrize("value", ["0", "ten", "-3"])
def test_a_bad_question_limit_stops_with_a_message(tmp_path, monkeypatch, value):
    file = write_questions(tmp_path, ['Acme,simple,One?,"[]"'])
    monkeypatch.setenv("QUESTION_LIMIT", value)
    with pytest.raises(SystemExit, match="QUESTION_LIMIT must be a whole number"):
        common.read_questions(file)


def test_a_missing_question_file_names_the_file(tmp_path):
    with pytest.raises(SystemExit, match="question file not found: .*nope.csv"):
        common.read_questions(tmp_path / "nope.csv")


def test_a_row_with_the_wrong_number_of_columns_names_its_line(tmp_path):
    file = write_questions(tmp_path, ['Acme,simple,Who?,"[]"', "Acme,simple,no facts here"])
    with pytest.raises(SystemExit, match=r"line 3: expected 4 columns .* found 3"):
        common.read_questions(file)


def test_supporting_facts_that_are_not_json_name_their_line(tmp_path):
    file = write_questions(tmp_path, ["Acme,simple,Who?,not json"])
    with pytest.raises(SystemExit, match="line 2: the supporting facts are not valid JSON"):
        common.read_questions(file)


def test_a_file_with_only_a_header_stops(tmp_path):
    with pytest.raises(SystemExit, match="has no questions"):
        common.read_questions(write_questions(tmp_path, []))


# ============================================================================
# GROUP 2: plain and with-path chunks (Chroma)
# ============================================================================


@pytest.fixture
def chroma(monkeypatch):
    """An in-memory Chroma with one collection: 6 Acme chunks, 1 CloudWay-24 chunk, 1 Beta chunk."""
    memory = chromadb.EphemeralClient()
    for old in memory.list_collections():
        memory.delete_collection(old.name)
    collection = memory.create_collection("plain_chunks_docx", configuration={"hnsw": {"space": "cosine"}},
                                          embedding_function=None)
    ids = [f"a{n}" for n in range(6)] + ["c1", "b1"]
    companies = ["Acme"] * 6 + ["CloudWay-24", "Beta"]
    vectors = [unit(1, n * 0.1, 0) for n in range(6)] + [unit(0, 0, 1), unit(1, 0, 0)]
    collection.add(ids=ids, embeddings=[v.tolist() for v in vectors], documents=["text " + i for i in ids],
                   metadatas=[{"company": c, "doc_key": "guide", "path": "Guide > " + i, "first_line": 1,
                               "last_line": 2, "locations": "[]"} for i, c in zip(ids, companies)])
    monkeypatch.setattr(common.chromadb, "HttpClient", lambda host, port: memory)
    return memory


@pytest.fixture
def chroma_run(monkeypatch, chroma, out_dir):
    """Three questions and a model that points each one at a chosen chunk."""
    questions = [question("q0001", "Acme", "acme question"), question("q0002", "Cloudway 24", "cloud question"),
                 question("q0003", "Beta", "beta question")]
    model = FakeModel({"acme question": unit(1, 0, 0), "cloud question": unit(0, 0, 1),
                       "beta question": unit(1, 0, 0)})
    monkeypatch.setattr(common, "read_questions", lambda: questions)
    monkeypatch.setattr(common, "load_model", lambda: model)
    return model


def test_each_question_gets_the_5_closest_chunks_of_its_own_company(chroma_run, out_dir):
    common.retrieve_chroma_top5("plain_chunks_docx")
    data = saved(out_dir, "docx", "plain_chunks_top5.json")
    assert data["collection"] == "plain_chunks_docx" and data["top_k"] == 5
    acme = data["questions"][0]["retrieved"]
    assert [c["chunk_id"] for c in acme] == ["a0", "a1", "a2", "a3", "a4"]      # closest first, Beta's b1 left out
    assert [c["rank"] for c in acme] == [1, 2, 3, 4, 5]
    assert set(acme[0]) == {"rank", "chunk_id", "distance", "company", "doc_key", "path", "first_line", "last_line", "text"}
    assert acme[0]["text"] == "text a0" and acme[0]["distance"] == pytest.approx(0, abs=1e-4)


def test_the_company_name_is_fixed_before_searching(chroma_run, out_dir):
    common.retrieve_chroma_top5("plain_chunks_docx")
    cloud = saved(out_dir, "docx", "plain_chunks_top5.json")["questions"][1]
    assert cloud["company"] == "Cloudway 24"                                  # the question keeps its own spelling
    assert [c["chunk_id"] for c in cloud["retrieved"]] == ["c1"]


def test_a_company_with_fewer_than_5_chunks_gets_what_there_is(chroma_run, out_dir, capsys):
    common.retrieve_chroma_top5("plain_chunks_docx")
    beta = saved(out_dir, "docx", "plain_chunks_top5.json")["questions"][2]
    assert [c["chunk_id"] for c in beta["retrieved"]] == ["b1"]
    assert "questions with fewer than 5 chunks found: 2" in capsys.readouterr().out


def test_a_missing_chroma_collection_stops_before_the_model_loads(chroma_run, out_dir):
    with pytest.raises(SystemExit, match="Chroma has no collection chunks_with_path.*python -m src.indexing.runner"):
        common.retrieve_chroma_top5("chunks_with_path")
    assert not chroma_run.used
    assert not out_dir.exists()


def test_chroma_not_running_stops_with_how_to_start_it(chroma_run, monkeypatch):
    def no_server(host, port):
        raise ValueError("Could not connect to a Chroma server")

    monkeypatch.setattr(common.chromadb, "HttpClient", no_server)
    with pytest.raises(SystemExit, match="cannot reach Chroma at localhost:8000.*chroma run"):
        common.retrieve_chroma_top5("plain_chunks")
    assert not chroma_run.used


# ============================================================================
# GROUP 3: enriched chunks, step 1 (Qdrant, three searches + RRF)
# ============================================================================


@pytest.fixture
def qdrant(monkeypatch):
    """An in-memory Qdrant collection with 4 Acme chunks and 1 Beta chunk, each with the three indexes."""
    memory = QdrantClient(":memory:")
    memory.create_collection("enriched_chunks", vectors_config={
        "text": VectorParams(size=3, distance=Distance.COSINE),
        "summary_questions": VectorParams(size=3, distance=Distance.COSINE)},
        sparse_vectors_config={"keywords": SparseVectorParams()})
    chunks = [("a1", "Acme", unit(1, 0, 0), unit(0, 1, 0), "login portal"),
              ("a2", "Acme", unit(0, 1, 0), unit(1, 0, 0), "billing"),
              ("a3", "Acme", unit(0, 0, 1), unit(0, 0, 1), "login"),
              ("a4", "Acme", unit(1, 1, 1), unit(1, 1, 1), "other"),
              ("b1", "Beta", unit(1, 0, 0), unit(1, 0, 0), "login portal")]
    points = []
    for n, (chunk_id, company, text, summary, keywords) in enumerate(chunks):
        sparse = word_counts(keywords)
        points.append(PointStruct(id=n, vector={
            "text": text.tolist(), "summary_questions": summary.tolist(),
            "keywords": SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist())},
            payload={"chunk_id": chunk_id, "company": company, "doc_key": ["guide"], "path": "Guide",
                     "first_line": 1, "last_line": 2, "text": "text " + chunk_id}))
    memory.upsert("enriched_chunks", points)
    monkeypatch.setattr(retrieve_top50, "QdrantClient", lambda url: memory)
    return memory


@pytest.fixture
def qdrant_run(monkeypatch, qdrant, out_dir):
    questions = [question("q0001", "Acme", "login portal")]
    model = FakeModel({"login portal": unit(1, 0, 0)})
    monkeypatch.setattr(retrieve_top50, "read_questions", lambda: questions)
    monkeypatch.setattr(retrieve_top50, "load_model", lambda: model)
    monkeypatch.setattr(retrieve_top50, "load_bm25_model", lambda: FakeBM25())
    return model


def test_the_three_searches_are_merged_and_saved_with_where_each_chunk_was_found(qdrant_run, out_dir):
    retrieve_top50.main("enriched_chunks")
    data = saved(out_dir, "md", "enriched_chunks_top50.json")
    retrieved = data["questions"][0]["retrieved"]
    assert data["top_k"] == 50
    assert retrieved[0]["chunk_id"] == "a1"                                   # first in the text and keyword searches
    assert retrieved[0]["found_in"]["text"] == 1 and retrieved[0]["found_in"]["keywords"] == 1
    assert retrieved[0]["doc_key"] == "guide"                                 # the list is joined into text
    assert [c["rank"] for c in retrieved] == list(range(1, len(retrieved) + 1))
    assert all(c["rrf_points"] > 0 for c in retrieved)


def test_only_the_questions_company_is_searched(qdrant_run, out_dir):
    retrieve_top50.main("enriched_chunks")
    retrieved = saved(out_dir, "md", "enriched_chunks_top50.json")["questions"][0]["retrieved"]
    assert {c["chunk_id"] for c in retrieved} == {"a1", "a2", "a3", "a4"}       # Beta's b1 never appears


def test_no_more_than_top_k_chunks_are_kept(qdrant_run, out_dir, monkeypatch):
    monkeypatch.setattr(retrieve_top50, "TOP_K", 2)
    retrieve_top50.main("enriched_chunks")
    assert len(saved(out_dir, "md", "enriched_chunks_top50.json")["questions"][0]["retrieved"]) == 2


def test_another_source_is_saved_in_its_own_folder(qdrant_run, qdrant, out_dir):
    qdrant.create_collection("enriched_chunks_docling", vectors_config={
        "text": VectorParams(size=3, distance=Distance.COSINE),
        "summary_questions": VectorParams(size=3, distance=Distance.COSINE)},
        sparse_vectors_config={"keywords": SparseVectorParams()})
    retrieve_top50.main("enriched_chunks_docling")
    assert saved(out_dir, "docling", "enriched_chunks_top50.json")["questions"][0]["retrieved"] == []


def test_a_missing_qdrant_collection_stops_before_the_models_load(qdrant_run, out_dir):
    with pytest.raises(SystemExit, match="Qdrant has no collection enriched_chunks_docx.*src.indexing.runner"):
        retrieve_top50.main("enriched_chunks_docx")
    assert not qdrant_run.used and not out_dir.exists()


def test_qdrant_not_running_stops_with_how_to_start_it(qdrant_run, monkeypatch):
    class NoServer:
        def collection_exists(self, name):
            raise ConnectionError("connection refused")

    monkeypatch.setattr(retrieve_top50, "QdrantClient", lambda url: NoServer())
    with pytest.raises(SystemExit, match="cannot reach Qdrant.*docker start qdrant"):
        retrieve_top50.main("enriched_chunks")
    assert not qdrant_run.used


# ============================================================================
# GROUP 4: enriched chunks, step 2 (the reranker)
# ============================================================================


def candidate(rank, chunk_id):
    return {"rank": rank, "chunk_id": chunk_id, "path": "Guide", "text": "text " + chunk_id, "rrf_points": 0.1}


def write_top50(out_dir, questions, folder="md"):
    file = out_dir / folder / "enriched_chunks_top50.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"collection": "x", "top_k": 50, "questions": questions}), encoding="utf-8")
    return file


@pytest.fixture
def reranker(monkeypatch, out_dir):
    """No real model: a chunk's score is the number at the end of its id (c7 -> 7). Records each question scored."""
    scored = []

    def score_pairs(tokenizer, model, device, question_text, texts):
        scored.append(question_text)
        return [float(text.rsplit("c", 1)[1]) for text in texts]

    monkeypatch.setattr(rerank_top5, "load_reranker", lambda: (None, None, "cpu"))
    monkeypatch.setattr(rerank_top5, "score_pairs", score_pairs)
    return scored


def top50_question(qid, chunk_numbers):
    item = question(qid, "Acme", "question " + qid)
    item["retrieved"] = [candidate(rank + 1, f"c{n}") for rank, n in enumerate(chunk_numbers)]
    return item


def test_the_5_highest_scores_are_kept_with_where_the_merge_had_put_them(reranker, out_dir):
    write_top50(out_dir, [top50_question("q0001", [3, 9, 1, 7, 5, 8, 2])])
    rerank_top5.main("enriched_chunks")
    data = saved(out_dir, "md", "enriched_chunks_reranked_top5.json")
    best = data["questions"][0]["retrieved"]
    assert data["collection"] == "enriched_chunks_reranked" and data["top_k"] == 5
    assert [c["chunk_id"] for c in best] == ["c9", "c8", "c7", "c5", "c3"]
    assert [c["rank"] for c in best] == [1, 2, 3, 4, 5]
    assert [c["rrf_position"] for c in best] == [2, 6, 4, 5, 1]
    assert best[0]["rerank_score"] == 9.0


def test_the_questions_keep_their_order_and_the_partial_file_is_removed(reranker, out_dir, monkeypatch):
    monkeypatch.setattr(rerank_top5, "SAVE_EVERY", 1)
    write_top50(out_dir, [top50_question("q0001", [1, 2]), top50_question("q0002", [4, 3])])
    rerank_top5.main("enriched_chunks")
    data = saved(out_dir, "md", "enriched_chunks_reranked_top5.json")
    assert [q["id"] for q in data["questions"]] == ["q0001", "q0002"]
    assert not (out_dir / "md" / "enriched_chunks_reranked_top5.partial.json").exists()


def test_a_second_run_continues_from_the_partial_file(reranker, out_dir):
    write_top50(out_dir, [top50_question("q0001", [1, 2]), top50_question("q0002", [4, 3])])
    partial = out_dir / "md" / "enriched_chunks_reranked_top5.partial.json"
    partial.write_text(json.dumps({"q0001": [candidate(1, "c99")]}), encoding="utf-8")

    rerank_top5.main("enriched_chunks")
    assert reranker == ["question q0002"]                                     # q0001 was not scored again
    data = saved(out_dir, "md", "enriched_chunks_reranked_top5.json")
    assert data["questions"][0]["retrieved"][0]["chunk_id"] == "c99"


def test_a_score_that_is_not_a_number_stops_the_run(reranker, out_dir, monkeypatch):
    monkeypatch.setattr(rerank_top5, "score_pairs", lambda *args: [1.0, float("nan")])
    write_top50(out_dir, [top50_question("q0001", [1, 2])])
    with pytest.raises(SystemExit, match=r"A score is not a number \(q0001\)"):
        rerank_top5.main("enriched_chunks")
    assert not (out_dir / "md" / "enriched_chunks_reranked_top5.json").exists()


def test_a_missing_top50_file_says_which_step_to_run_first(reranker, out_dir):
    with pytest.raises(SystemExit, match="enriched_chunks_top50.json not found. Run python -m src.retrieval.enriched.retrieve_top50"):
        rerank_top5.main("enriched_chunks")


@pytest.mark.parametrize("content, fault", [
    ("{not json", "is not valid JSON"),
    ('{"collection": "x", "questions": []}', "has no questions"),
    ('["a list"]', "has no questions"),
    ('{"questions": [{"id": "q0001", "retrieved": []}]}', "question q0001 has no retrieved chunks"),
])
def test_a_broken_top50_file_is_named_with_its_fault(reranker, out_dir, content, fault):
    file = out_dir / "md" / "enriched_chunks_top50.json"
    file.parent.mkdir(parents=True)
    file.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match=fault):
        rerank_top5.main("enriched_chunks")
    assert reranker == []


# ---- score_pairs with a tiny fake model ----------------------------------------


class FakeTokenizer:
    """Counts words as tokens. With a list of pairs it returns a batch that can be moved to a device."""

    def __call__(self, first, second, **settings):
        if isinstance(first, str):
            return {"input_ids": (first + " " + second).split()}
        lengths = torch.tensor([float(len(text.split())) for text in second])
        return SimpleNamespace(to=lambda device: {"lengths": lengths})


class FakeReranker:
    """The score of a pair is the number of words in the chunk."""

    def __call__(self, lengths):
        return SimpleNamespace(logits=lengths.view(-1, 1))


def test_scores_come_back_in_the_order_of_the_texts(monkeypatch):
    monkeypatch.setattr(rerank_top5, "BATCH_SIZE", 2)                         # several batches, sorted by length
    texts = ["one two three four", "one", "one two three", "one two"]
    scores = rerank_top5.score_pairs(FakeTokenizer(), FakeReranker(), "cpu", "q", texts)
    assert scores == [4.0, 1.0, 3.0, 2.0]


# ============================================================================
# GROUP 5: which collections the enriched steps accept
# ============================================================================


@pytest.mark.parametrize("name", ["enriched_chunks", "enriched_chunks_docx", "enriched_chunks_docling"])
def test_the_enriched_steps_accept_their_collections(name):
    assert common.pick_collection(["rerank_top5", name], "enriched_chunks") == name


@pytest.mark.parametrize("name", ["plain_chunks", "enriched_chunks_html", "enriched"])
def test_the_enriched_steps_refuse_other_collections(name):
    with pytest.raises(SystemExit, match=f"{name} is not a enriched_chunks collection"):
        common.pick_collection(["rerank_top5", name], "enriched_chunks")


@pytest.mark.parametrize("mps, device", [(True, "mps"), (False, "cpu")])
def test_the_reranker_loads_offline_from_the_local_models_folder(monkeypatch, mps, device):
    seen = {}

    class StandInModel:
        def to(self, where):
            seen["device"] = where

        def eval(self):
            seen["eval"] = True

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, revision):
            # The two settings must be in place before the library looks for the model.
            seen.update(tokenizer=name, tokenizer_revision=revision, offline=os.environ["HF_HUB_OFFLINE"],
                        home=os.environ["HF_HOME"])
            return "tokenizer"

    class AutoModelForSequenceClassification:
        @staticmethod
        def from_pretrained(name, revision, dtype):
            seen.update(model=name, model_revision=revision, dtype=dtype)
            return StandInModel()

    library = ModuleType("transformers")
    library.AutoTokenizer = AutoTokenizer
    library.AutoModelForSequenceClassification = AutoModelForSequenceClassification
    monkeypatch.setitem(sys.modules, "transformers", library)
    monkeypatch.setattr(rerank_top5.torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setenv("HF_HOME", "before")              # set here so the test puts them back afterwards
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    tokenizer, model, chosen = rerank_top5.load_reranker()
    assert tokenizer == "tokenizer" and chosen == device and seen["device"] == device and seen["eval"]
    assert seen["tokenizer"] == seen["model"] == rerank_top5.RERANKER_NAME
    assert seen["tokenizer_revision"] == seen["model_revision"] == rerank_top5.RERANKER_REVISION
    assert seen["offline"] == "1" and seen["home"].endswith("libraries/embedding_models")
    assert seen["dtype"] == torch.float32


def test_a_long_run_says_how_far_it_is_every_200_questions(monkeypatch, qdrant, out_dir, capsys):
    questions = [question(f"q{n:04d}", "Acme", "login portal") for n in range(1, 201)]
    monkeypatch.setattr(retrieve_top50, "read_questions", lambda: questions)
    monkeypatch.setattr(retrieve_top50, "load_model", lambda: FakeModel({"login portal": unit(1, 0, 0)}))
    monkeypatch.setattr(retrieve_top50, "load_bm25_model", lambda: FakeBM25())
    retrieve_top50.main("enriched_chunks")
    assert "done 200 of 200" in capsys.readouterr().out
    assert len(saved(out_dir, "md", "enriched_chunks_top50.json")["questions"]) == 200
