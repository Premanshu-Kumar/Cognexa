"""
Reranking Tests
================
Uses a real ChromaDB store but fake models, so it runs fast.

Run:
    pytest tests/test_reranking.py -v
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.rag import embeddings, reranking
from backend.rag.pipeline import IndexingPipeline
from evaluation import run
from tests.test_documents import FakeModel


class FakeCrossEncoder:
    """Prefers chunks containing "best" and records what it was asked."""

    fails = False

    def __init__(self, name):
        if name == "missing":
            raise OSError("no such model")
        self.pairs = []

    def predict(self, pairs):
        if self.fails:
            raise RuntimeError("out of memory")
        self.pairs = pairs
        return [1.0 if "best" in text else 0.0 for _, text in pairs]


@pytest.fixture
def make_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(reranking, "CrossEncoder", FakeCrossEncoder)

    def make(model="fake", **options):
        pipeline = IndexingPipeline(
            persist_directory=str(tmp_path / "store"),
            llm_provider="stub",
            rerank_model=model,
            **options,
        )
        for name, text in {
            "a.txt": "leave leave leave",
            "b.txt": "leave leave policy",
            "c.txt": "the best leave answer is hidden behind other words",
        }.items():
            path = tmp_path / name
            path.write_text(text)
            pipeline.process_document(str(path))
        return pipeline
    return make


def sources(result):
    return [hit["metadata"]["source"] for hit in result["results"]]


def test_reranker_promotes_result_outside_top_k(make_pipeline):
    pipeline = make_pipeline()
    result = pipeline.retriever.retrieve("leave", top_k=1)
    assert sources(result) == ["c.txt"]
    assert result["results"][0]["rerank_score"] == 1.0

    pipeline.retriever.reranker = None
    assert sources(pipeline.retriever.retrieve("leave", top_k=1)) == ["a.txt"]


def test_candidate_limit(make_pipeline):
    pipeline = make_pipeline(rerank_candidates=2)
    pipeline.retriever.retrieve("leave", top_k=1)
    assert len(pipeline.retriever.reranker.model.pairs) == 2

    # Never fewer candidates than results asked for
    assert len(sources(pipeline.retriever.retrieve("leave", top_k=3))) == 3


def test_ties_keep_search_order(make_pipeline):
    result = make_pipeline().retriever.retrieve("leave", top_k=3)
    assert sources(result) == ["c.txt", "a.txt", "b.txt"]


def test_reranker_sees_the_whole_follow_up(make_pipeline):
    pipeline = make_pipeline()
    pipeline.retriever.retrieve(
        "And for interns?",
        conversation_history=[{"role": "user", "content": "How much annual leave?"}],
    )
    query, _ = pipeline.retriever.reranker.model.pairs[0]
    assert query == "How much annual leave? And for interns?"


def test_similarity_cutoff_still_applies(make_pipeline):
    result = make_pipeline().retriever.retrieve("leave", top_k=3, min_similarity=0.99)
    assert "c.txt" not in sources(result)


def test_search_survives_reranker_failures(make_pipeline, monkeypatch):
    assert make_pipeline("missing").retriever.reranker is None

    pipeline = make_pipeline()
    monkeypatch.setattr(FakeCrossEncoder, "fails", True)
    assert sources(pipeline.retriever.retrieve("leave", top_k=2)) == ["a.txt", "b.txt"]


def test_evaluation_compares_with_and_without_reranking(make_pipeline):
    pipeline = make_pipeline()
    reranker = pipeline.retriever.reranker
    data = run.evaluate(pipeline)
    assert set(data["variants"]) == set(run.VARIANTS)
    assert pipeline.retriever.reranker is reranker  # restored
    assert "| + both and reranking |" in run.render_report(data)
