"""
Evaluation Tests
=================
Checks the metrics, the question labels, and a full run with a fake
embedding model.

Run:
    pytest tests/test_evaluation.py -v
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.rag import embeddings
from backend.rag.ingestion import DocumentIngestor
from backend.rag.pipeline import IndexingPipeline
from evaluation import metrics, run, sample
from evaluation.pdf import build_pdf, read_pages
from tests.test_documents import FakeModel


def record(**overrides):
    return {
        "category": "direct", "intent": "rag_query", "predicted_intent": "rag_query",
        "pages": [["a.pdf", 1]], "facts": [["20 days"]], "context": "", "answer": "",
        "retrieved": [["b.pdf", 1, 0.6, False], ["a.pdf", 1, 0.3, False]], "latency_ms": 5.0,
        **overrides,
    }


class TestMetrics:
    def test_ranking_scores(self):
        scores = metrics.summarize([
            record(),
            record(retrieved=[["a.pdf", 1, 0.9, False]]),
            record(retrieved=[["a.pdf", 2, 0.9, False]]),  # right file, wrong page
            record(retrieved=[]),
        ])
        assert scores["hit_at_1"] == 0.25
        assert scores["hit_at_k"] == 0.5
        assert scores["mrr"] == pytest.approx((0.5 + 1) / 4)
        assert scores["citation_precision"] == pytest.approx((0.5 + 1) / 4)

    def test_page_recall_counts_every_needed_page(self):
        scores = metrics.summarize([record(pages=[["a.pdf", 1], ["a.pdf", 2]])])
        assert scores["page_recall"] == 0.5

    def test_facts_ignore_case_commas_and_line_breaks(self):
        facts = [["INR 7,500"], ["two weeks", "2 weeks"]]
        assert metrics.contains_facts("inr 7500 ... 2\nweeks", facts)
        assert not metrics.contains_facts("INR 7,500", facts)

    def test_inapplicable_metrics_are_none(self):
        scores = metrics.summarize([record(pages=[], facts=[], predicted_intent=None)])
        assert scores["hit_at_1"] is None
        assert scores["routing_accuracy"] is None

    def test_threshold_sweep(self):
        rows = metrics.threshold_sweep(
            [record(), record(category="unanswerable", pages=[], facts=[])], [0.0, 0.5, 0.7]
        )
        assert [r["hit_at_k"] for r in rows] == [1, 0, 0]
        assert [r["unanswerable_blocked"] for r in rows] == [0, 0, 1]

    def test_threshold_sweep_keeps_exact_matches(self):
        [row] = metrics.threshold_sweep(
            [record(retrieved=[["a.pdf", 1, 0.1, True]])], [0.5]
        )
        assert row["hit_at_k"] == 1

    def test_answer_scores(self):
        scores = metrics.summarize_answers([
            record(answer="You get 20 days."),
            record(answer="I don't have enough information."),
            record(category="unanswerable", facts=[], answer="I don't have enough information."),
        ])
        assert scores == {
            "answer_accuracy": 0.5, "correct_refusals": 1.0, "wrong_refusals": 0.5,
        }


class TestDataset:
    def test_labels_match_the_documents(self, tmp_path):
        """Every fact must be extractable from a page labelled as its source."""
        pages = {}
        for path in (run.HERE / "corpus").glob("*.txt"):
            pdf = tmp_path / f"{path.stem}.pdf"
            pdf.write_bytes(build_pdf(read_pages(path)))
            for page in DocumentIngestor().extract_text(str(pdf))["pages"]:
                pages[pdf.name, page["page"]] = page["text"]

        questions = run.load_questions()
        assert len({q["id"] for q in questions}) == len(questions)
        for q in questions:
            text = "\n".join(pages[tuple(p)] for p in q["pages"])
            assert metrics.contains_facts(text, q["facts"]), q["id"]


def test_full_run_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
    pipeline = IndexingPipeline(
        persist_directory=str(tmp_path / "store"), llm_provider="stub"
    )
    run.index_corpus(pipeline, tmp_path)
    data = run.evaluate(pipeline)

    assert data["scores"]["rag"]["questions"] == len(run.load_questions())
    assert data["scores"]["rag"]["hit_at_k"] > 0.5
    assert data["scores"]["rag"]["routing_accuracy"] is None
    assert data["scores"]["jev"]["routing_accuracy"] > 0.5
    assert set(data["variants"]) == set(run.VARIANTS) - {"rerank"}  # no reranker
    assert pipeline.retriever.hybrid and pipeline.retriever.use_history  # restored
    report = run.render_report(data)
    assert "| Correct page ranked first |" in report
    assert "| + both |" in report


# ═══════════════════════════════════════════════════════════
# Small sample with a real LLM
# ═══════════════════════════════════════════════════════════

class TestSample:
    def test_pick_is_repeatable_and_complete(self):
        questions = run.load_questions()
        chosen = sample.pick(questions, seed=1)
        assert chosen == sample.pick(questions, seed=1)
        assert chosen != sample.pick(questions, seed=2)
        assert len({q["id"] for q in chosen}) == sum(sample.SAMPLE.values()) == 20
        assert all(q.get("holdout") for q in chosen if q["category"] == "paraphrase")

    @pytest.mark.parametrize("pages, facts, answer, expected", [
        ([["a", 1]], [["30 days"]], "Within 30\u202fdays.", True),
        ([["a", 1]], [["30 days"]], "Within 60 days.", False),
        ([["a", 1]], [["30 days"]], "I don't have enough information.", False),
        ([["a", 1]], [], "A summary.", None),
        ([], [], "I don't have enough information.", True),
        ([], [], "Yes, parking is free.", False),
    ])
    def test_judge(self, pages, facts, answer, expected):
        record = {"pages": pages, "facts": facts, "answer": answer}
        assert sample.judge(record) is expected

    def test_report_shows_answers_and_problems(self):
        record = {
            "question": "And for interns?", "category": "followup",
            "pages": [["a", 1]], "facts": [["12 days"]], "answer": "12 days.",
            "history": [{"role": "user", "content": "How much leave?"},
                        {"role": "assistant", "content": "22 days."}],
            "verification": {"status": "corrected", "problems": ["22 is wrong"]},
        }
        report = sample.render([record], "test-model", seed=1)
        assert "**Scored right:** 1 of 1" in report
        assert "> 12 days." in report
        assert 'After: "How much leave?"' in report
        assert "- 22 is wrong" in report
