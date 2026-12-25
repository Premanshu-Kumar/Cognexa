"""
Hybrid & Conversation-Aware Search Tests
=========================================
Uses a real ChromaDB store but a fake embedding model, so it runs fast.

Run:
    pytest tests/test_hybrid_search.py -v
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.orchestrator import JEVOrchestrator
from backend.rag import embeddings
from backend.rag.context import contextualize, is_follow_up
from backend.rag.keyword import KeywordIndex, identifiers, tokenize
from backend.rag.pipeline import IndexingPipeline
from tests.test_documents import FakeModel


# ═══════════════════════════════════════════════════════════
# Keyword index
# ═══════════════════════════════════════════════════════════

class TestKeywordIndex:
    def test_tokenize(self):
        assert tokenize("What is form FIN-204?") == ["form", "fin-204", "fin", "204"]
        assert tokenize("Gifts") == tokenize("gift")
        assert tokenize("छुट्टी नीति")  # not only English

    def test_identifiers(self):
        text = "Send FIN-204 to pay@x.example for G7 staff by 2 May"
        assert identifiers(text) == {"fin-204", "pay@x.example", "g7"}

    def test_rare_terms_count_more(self):
        index = KeywordIndex(
            ["a", "b", "c"], ["claim form FIN-204", "claim form", "claim form leave"]
        )
        scores = index.scores("claim form FIN-204")
        assert scores["a"] > 2 * scores["b"]
        assert all(0 < s <= 1 for s in scores.values())

    def test_nothing_to_match(self):
        assert KeywordIndex([], []).scores("leave") == {}
        assert KeywordIndex(["a"], ["leave"]).scores("what is the") == {}


# ═══════════════════════════════════════════════════════════
# Follow-up detection
# ═══════════════════════════════════════════════════════════

def user(*questions):
    return [
        turn
        for q in questions
        for turn in ({"role": "user", "content": q}, {"role": "assistant", "content": "ok"})
    ]


class TestContext:
    @pytest.mark.parametrize("question", [
        "And for contractors?", "What about weekends?", "Can I cancel it?",
        "Are they paid?", "How long?", "Why?",
    ])
    def test_follow_ups(self, question):
        assert is_follow_up(question)

    @pytest.mark.parametrize("question", [
        "What is the dress code?",
        "Is it okay to work from a cafe?",
        "How many holidays are there this year?",
        "What is FIN-204?",
        "Which laptops that are encrypted can travel?",
    ])
    def test_standalone_questions(self, question):
        assert not is_follow_up(question)

    def test_adds_the_question_referred_to(self):
        assert contextualize("And for interns?", user("How much annual leave?")) == (
            "How much annual leave? And for interns?"
        )

    def test_looks_past_earlier_follow_ups(self):
        history = user("What is the dress code?", "How much annual leave?", "And for interns?")
        assert contextualize("Is it paid?", history) == (
            "How much annual leave? And for interns? Is it paid?"
        )

    def test_new_topic_is_left_alone(self):
        history = user("How much annual leave?")
        assert contextualize("What is the dress code?", history) == "What is the dress code?"

    def test_ignores_current_question_in_history(self):
        history = user("How much annual leave?") + [{"role": "user", "content": "Is it paid?"}]
        assert contextualize("Is it paid?", history) == "How much annual leave? Is it paid?"

    def test_no_history(self):
        assert contextualize("Is it paid?") == "Is it paid?"


# ═══════════════════════════════════════════════════════════
# Hybrid search
# ═══════════════════════════════════════════════════════════

class BlindModel(FakeModel):
    """Gives texts with a code vectors opposite to every other text."""

    def encode(self, texts, **kwargs):
        signs = [-1.0 if "Client entertainment" in t else 1.0 for t in texts]
        return np.array([[sign] * 256 for sign in signs])


@pytest.fixture
def make_pipeline(tmp_path, monkeypatch):
    def make(model=FakeModel, **options):
        monkeypatch.setattr(embeddings, "SentenceTransformer", model)
        pipeline = IndexingPipeline(
            persist_directory=str(tmp_path / "store"), llm_provider="stub", **options
        )
        pipeline.add = lambda name, text: _add(pipeline, tmp_path / name, text)
        return pipeline
    return make


def _add(pipeline, path, text):
    path.write_text(text, encoding="utf-8")
    return pipeline.process_document(str(path))["document_id"]


class TestHybridSearch:
    def test_finds_code_that_embeddings_miss(self, make_pipeline):
        pipeline = make_pipeline(BlindModel)
        for i in range(25):  # more than the candidate pool
            pipeline.add(f"{i}.txt", f"Filler document {i}")
        pipeline.add("target.txt", "Client entertainment uses FIN-204")

        # Similarity is -1, but a code match survives the cutoff
        result = pipeline.retriever.retrieve("fin-204", top_k=30, min_similarity=0.5)
        [hit] = [r for r in result["results"] if r["exact_match"]]
        assert hit["metadata"]["source"] == "target.txt"
        assert hit["similarity"] == pytest.approx(-1)

        pipeline.retriever.hybrid = False
        result = pipeline.retriever.retrieve("fin-204", top_k=5, min_similarity=0.5)
        assert "target.txt" not in result["sources"]

    def test_similarity_matches_plain_search(self, make_pipeline):
        pipeline = make_pipeline()
        pipeline.add("a.txt", "Annual leave is 20 days")
        manager = pipeline.embedding_manager
        [plain] = manager.search("annual leave")
        [hybrid] = manager.hybrid_search("annual leave")
        assert hybrid["similarity"] == plain["similarity"]

        chunk_id = manager.collection.get()["ids"][0]
        vector = manager.model.encode(["annual leave"])[0]
        fetched = manager._fetch(vector, [chunk_id])[chunk_id]
        assert fetched["similarity"] == pytest.approx(plain["similarity"], abs=1e-3)

    def test_index_follows_uploads_and_deletes(self, make_pipeline):
        pipeline = make_pipeline()
        search = lambda: pipeline.retriever.retrieve("FIN-204")["results"]
        pipeline.add("a.txt", "Nothing here")
        assert not any(r["exact_match"] for r in search())

        doc_id = pipeline.add("b.txt", "Use FIN-204")
        assert any(r["exact_match"] for r in search())

        pipeline.delete_document(doc_id)
        assert not any(r["exact_match"] for r in search())

    def test_empty_store(self, make_pipeline):
        assert make_pipeline().retriever.retrieve("leave")["results"] == []


class TestFollowUpSearch:
    @pytest.mark.parametrize("question", ["And for interns?", "Summarize it", "Compare them"])
    def test_every_tool_uses_the_conversation(self, make_pipeline, question):
        pipeline = make_pipeline(top_k=1)
        pipeline.add("leave.txt", "Annual leave is 20 days, annual leave for all")
        pipeline.add("office.txt", "Office parking for guests")
        orchestrator = JEVOrchestrator(pipeline=pipeline, top_k=1)

        orchestrator.orchestrate("How much annual leave?", session_id="s")
        result = orchestrator.orchestrate(question, session_id="s")
        assert result["sources"] == ["leave.txt"]

    def test_can_be_switched_off(self, make_pipeline):
        pipeline = make_pipeline(search_with_history=False)
        result = pipeline.retriever.retrieve(
            "And for interns?", conversation_history=user("How much annual leave?")
        )
        assert result["search_query"] == "And for interns?"
