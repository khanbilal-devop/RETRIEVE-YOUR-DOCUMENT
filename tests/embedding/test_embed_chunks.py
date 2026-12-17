"""Tests for the text and vector steps of src/embedding/embed_chunks.py.

The BGE-M3 model is never loaded: embed_variant gets a small stand-in model, and load_model gets
stand-in torch and sentence_transformers modules.
"""

import json
import os
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from src.embedding import embed_chunks

CHUNK = {
    "id": "acme_guide_1",
    "path": "Guide > Cargo",
    "text": "The boot holds 400 litres.",
    "locations": [{"line": 3}],
    "enrichment": {
        "summary": "Boot space.",
        "questions": ["How big is the boot?", "Is there a spare wheel?"],
        "keywords": ["boot", "litres"],
        "related_words": ["trunk", "luggage"],
    },
}


def with_enrichment(**fields):
    """The chunk above with some enrichment fields changed."""
    return {**CHUNK, "enrichment": {**CHUNK["enrichment"], **fields}}


# ============================================================================
# GROUP 1: the text of each variant
# ============================================================================


def test_plain_is_the_chunk_text_only():
    assert embed_chunks.make_text(CHUNK, "plain") == "The boot holds 400 litres."


def test_with_path_puts_the_path_on_the_first_line():
    assert embed_chunks.make_text(CHUNK, "with_path") == "Guide > Cargo\nThe boot holds 400 litres."


def test_summary_questions_is_the_summary_then_one_question_per_line():
    assert embed_chunks.make_text(CHUNK, "summary_questions") == (
        "Boot space.\nHow big is the boot?\nIs there a spare wheel?")


def test_summary_questions_without_questions_is_the_summary_only():
    assert embed_chunks.make_text(with_enrichment(questions=[]), "summary_questions") == "Boot space."


def test_enriched_adds_every_field_after_the_path_and_text():
    assert embed_chunks.make_text(CHUNK, "enriched").split("\n") == [
        "Guide > Cargo",
        "The boot holds 400 litres.",
        "Summary: Boot space.",
        "Questions: How big is the boot? | Is there a spare wheel?",
        "Keywords: boot, litres",
        "Related words: trunk, luggage",
    ]


def test_enriched_leaves_out_the_fields_the_model_left_empty():
    chunk = with_enrichment(summary="", questions=[], keywords=[], related_words=[])
    assert embed_chunks.make_text(chunk, "enriched") == "Guide > Cargo\nThe boot holds 400 litres."


def test_an_unknown_variant_stops_with_its_name():
    with pytest.raises(ValueError, match="unknown variant: bold"):
        embed_chunks.make_text(CHUNK, "bold")


# ============================================================================
# GROUP 2: reading the chunks and their locations
# ============================================================================


@pytest.mark.parametrize("location, key", [({"line": 3}, "line"), ({"page": 2}, "page"), ({"position": 7}, "position")])
def test_where_key_names_what_a_location_counts_in(location, key):
    assert embed_chunks.where_key({**CHUNK, "locations": [location]}) == key


def test_a_location_with_nothing_to_count_names_the_chunk():
    with pytest.raises(ValueError, match="no line, page or position: acme_guide_1"):
        embed_chunks.where_key({**CHUNK, "locations": [{"column": 1}]})


def write_chunks(folder, company, source, name, ids):
    """One enriched chunk file holding chunks with these ids."""
    path = folder / company / source / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{**CHUNK, "id": chunk_id} for chunk_id in ids]), encoding="utf-8")


def test_read_chunks_keeps_one_source_in_file_order_and_the_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(embed_chunks, "path_setting", lambda config, key: tmp_path)
    write_chunks(tmp_path, "Beta", "md", "a.json", ["b1"])
    write_chunks(tmp_path, "Acme", "md", "z.json", ["a2", "a3"])
    write_chunks(tmp_path, "Acme", "md", "b.json", ["a1"])
    write_chunks(tmp_path, "Acme", "docx", "b.json", ["d1"])
    write_chunks(tmp_path, "Acme", "pdf/docling", "b.json", ["p1"])
    assert [c["id"] for c in embed_chunks.read_chunks(None)] == ["a1", "a2", "a3", "b1"]          # Markdown by default
    assert [c["id"] for c in embed_chunks.read_chunks(2, "md")] == ["a1", "a2"]
    assert [c["id"] for c in embed_chunks.read_chunks(None, "docx")] == ["d1"]
    assert [c["id"] for c in embed_chunks.read_chunks(None, "pdf/docling")] == ["p1"]


# ============================================================================
# GROUP 3: embedding and saving, with a stand-in model
# ============================================================================


class StandInModel:
    """Looks like a SentenceTransformer: a tokenizer, a length limit and encode()."""

    def __init__(self, max_seq_length=50):
        self.max_seq_length = max_seq_length
        self.encoded = []

    def tokenizer(self, texts):
        return {"input_ids": [text.split() for text in texts]}          # one token per word

    def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
        self.encoded.append({"texts": texts, "batch_size": batch_size, "normalize": normalize_embeddings})
        return np.full((len(texts), 4), 0.5, dtype=np.float32)


def two_chunks(monkeypatch):
    chunks = [CHUNK, {**CHUNK, "id": "acme_guide_2", "text": "A spare wheel is under the floor."}]
    monkeypatch.setattr(embed_chunks, "read_chunks", lambda limit, source: chunks)


def test_embed_variant_saves_vectors_ids_and_info(monkeypatch, tmp_path):
    two_chunks(monkeypatch)
    model = StandInModel()
    embed_chunks.embed_variant("with_path", tmp_path / "out", model=model)
    assert model.encoded[0]["texts"][0] == "Guide > Cargo\nThe boot holds 400 litres."
    assert model.encoded[0]["batch_size"] == embed_chunks.BATCH_SIZE and model.encoded[0]["normalize"] is True
    assert np.load(tmp_path / "out" / "vectors.npy").shape == (2, 4)
    assert json.loads((tmp_path / "out" / "ids.json").read_text()) == ["acme_guide_1", "acme_guide_2"]
    info = json.loads((tmp_path / "out" / "info.json").read_text())
    assert info["variant"] == "with_path" and info["source"] == "md" and info["model"] == "BAAI/bge-m3"
    # The longest text: "Guide > Cargo" and the spare-wheel sentence, 10 words with the stand-in tokenizer.
    assert info["chunks"] == 2 and info["vector_size"] == 4 and info["longest_text_tokens"] == 10
    assert info["seconds"] >= 0


def test_a_text_longer_than_the_model_limit_stops_before_anything_is_saved(monkeypatch, tmp_path):
    two_chunks(monkeypatch)
    model = StandInModel(max_seq_length=5)
    with pytest.raises(SystemExit, match="longer than the model limit"):
        embed_chunks.embed_variant("plain", tmp_path / "out", source="docx", model=model)
    assert model.encoded == [] and not (tmp_path / "out").exists()


def test_embed_variant_loads_the_model_when_none_is_given(monkeypatch, tmp_path):
    two_chunks(monkeypatch)
    loads = []
    monkeypatch.setattr(embed_chunks, "load_model", lambda: loads.append(1) or StandInModel())
    embed_chunks.embed_variant("plain", tmp_path / "out", source="pdf/pymupdf")
    assert loads == [1]
    assert json.loads((tmp_path / "out" / "info.json").read_text())["source"] == "pdf/pymupdf"


@pytest.mark.parametrize("mps, device", [(True, "mps"), (False, "cpu")])
def test_load_model_reads_the_local_models_folder_offline(monkeypatch, mps, device):
    seen = {}

    class StandInSentenceTransformer:
        def __init__(self, name, device, revision):
            # The two settings must be in place before the library looks for the model.
            seen.update(name=name, device=device, revision=revision, home=os.environ["HF_HOME"],
                        offline=os.environ["HF_HUB_OFFLINE"])

    library = ModuleType("sentence_transformers")
    library.SentenceTransformer = StandInSentenceTransformer
    torch = ModuleType("torch")
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("HF_HOME", "before")              # set here so the test puts them back afterwards
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    model = embed_chunks.load_model()
    assert isinstance(model, StandInSentenceTransformer)
    assert seen["name"] == "BAAI/bge-m3" and seen["device"] == device and seen["offline"] == "1"
    assert seen["revision"] == embed_chunks.MODEL_REVISION                   # always the same weights
    assert seen["home"].endswith("libraries/embedding_models")
