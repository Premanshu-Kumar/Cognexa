"""
Embedding Model Comparison Tests
=================================
Uses fake models, so nothing is downloaded.

Run:
    pytest tests/test_compare_models.py -v
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.config import settings
from backend.rag import embeddings
from evaluation import compare_models
from tests.test_documents import FakeModel


class RecordingModel(FakeModel):
    def __init__(self, name):
        self.seen = []

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        return super().encode(texts)


@pytest.mark.parametrize("model, query, document", [
    ("intfloat/e5-small-v2", "query: leave", "passage: leave"),
    ("BAAI/bge-small-en-v1.5",
     "Represent this sentence for searching relevant passages: leave", "leave"),
    ("all-MiniLM-L6-v2", "leave", "leave"),
])
def test_model_prefixes(tmp_path, monkeypatch, model, query, document):
    monkeypatch.setattr(embeddings, "SentenceTransformer", RecordingModel)
    manager = embeddings.EmbeddingManager(model, str(tmp_path / "store"))
    manager.add_documents([{"text": "leave", "metadata": {"source": "a"}}], "doc")
    [hit] = manager.search("leave")
    manager.hybrid_search("leave")

    assert manager.model.seen == [document, query, query]
    assert hit["text"] == "leave"  # the prefix is not stored


def test_scores_are_reused():
    class Model:
        calls = 0

        def predict(self, pairs):
            self.calls += len(pairs)
            return [len(text) for _, text in pairs]

    model = Model()
    cached = compare_models._CachedScores(model)
    assert cached.predict([("q", "a"), ("q", "bb")]) == [1, 2]
    assert cached.predict([("q", "bb"), ("q", "ccc")]) == [2, 3]
    assert model.calls == 3


def test_comparison_report(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(settings, "RERANK_MODEL", "")
    monkeypatch.setattr(compare_models, "KEYWORD_WEIGHTS", [0.1, 0.3])
    rows = compare_models.compare(["model-a", "model-b"], tmp_path)

    # The same fake model twice must score the same
    assert rows[0]["search"]["holdout"]["mrr"] == rows[1]["search"]["holdout"]["mrr"]
    assert "| model-b |" in compare_models.render(rows)
