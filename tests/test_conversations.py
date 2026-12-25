"""
Saved Conversation Tests
=========================
Uses a fake pipeline and a temporary database file.

Run:
    pytest tests/test_conversations.py -v
"""

from __future__ import annotations

import os
import sys
import threading

import pytest
from flask import Flask

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.orchestrator import JEVOrchestrator
from backend.api.routes import api_bp
from backend.conversations import ConversationStore

HIT = {
    "text": "Partners receive 4 weeks.",
    "similarity": 0.8,
    "distance": 0.2,
    "keyword_score": 0.5,
    "rerank_score": 3.0,
    "metadata": {"source": "leave.pdf", "page": 3, "document_id": "d1", "chunk_index": 7},
}


class FakePipeline:
    def __init__(self):
        self.error = None
        self.histories = []

    def query(self, question, conversation_history=None, **kwargs):
        self.histories.append(conversation_history)
        return {
            "success": True, "question": question, "answer": f"re: {question}",
            "sources": ["leave.pdf"], "results": [HIT], "provider": "groq",
            "model": "test-model", "tokens_used": 12,
            "error": self.error,
        }


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "new folder" / "chats.db")


@pytest.fixture
def store(path):
    return ConversationStore(path)


@pytest.fixture
def pipeline():
    return FakePipeline()


@pytest.fixture(params=["jev", "plain"])
def client(request, pipeline, store):
    app = Flask(__name__)
    app.config["PIPELINE"] = pipeline
    app.config["ORCHESTRATOR"] = (
        JEVOrchestrator(pipeline=pipeline, verify=False) if request.param == "jev" else None
    )
    app.config["CONVERSATIONS"] = store
    app.register_blueprint(api_bp)
    return app.test_client()


def ask(client, question="What is paternity leave?", **extra):
    return client.post("/api/chat", json={"question": question, "save": True, **extra})


class TestStore:
    def test_survives_a_restart(self, store, path):
        store.add_exchange("a", "First?", {"answer": "“Ja” – 4 weeks ✓"})
        store.add_exchange("a", "Second?", {"answer": "2"})
        chat = ConversationStore(path).get("a")
        assert chat["title"] == "First?"
        assert [e["question"] for e in chat["exchanges"]] == ["First?", "Second?"]
        assert chat["exchanges"][0]["response"] == {"answer": "“Ja” – 4 weeks ✓"}

    def test_lists_the_last_used_first(self, store):
        for chat in ("a", "b", "a"):
            store.add_exchange(chat, chat, {})
        assert [c["id"] for c in store.list()] == ["a", "b"]

    def test_long_questions_make_short_titles(self, store):
        store.add_exchange("a", "word \n " * 100, {})
        title = store.list()[0]["title"]
        assert len(title) <= 80 and title.startswith("word word") and title.endswith("…")

    def test_deleting_leaves_other_chats_and_no_traces(self, store, path):
        store.add_exchange("a", "A?", {"answer": "SECRET-ANSWER"})
        store.add_exchange("b", "B?", {"answer": "kept"})
        assert store.delete("a") is True
        assert store.delete("a") is False
        assert store.get("a") is None
        assert store.get("b")["exchanges"][0]["response"] == {"answer": "kept"}
        with open(path, "rb") as file:
            assert b"SECRET-ANSWER" not in file.read()

    def test_many_requests_at_once(self, store):
        threads = [
            threading.Thread(target=store.add_exchange, args=(f"c{i % 4}", f"q{i}", {}))
            for i in range(40)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sum(len(store.get(f"c{i}")["exchanges"]) for i in range(4)) == 40


class TestApi:
    def test_saves_and_opens_a_chat(self, client):
        first = ask(client).get_json()
        assert first["saved"] is True
        ask(client, "And adoption leave?", session_id=first["session_id"])

        [chat] = client.get("/api/conversations").get_json()["conversations"]
        assert chat["id"] == first["session_id"]
        assert chat["title"] == "What is paternity leave?"

        exchanges = client.get(f"/api/conversations/{chat['id']}").get_json()["exchanges"]
        assert [e["question"] for e in exchanges] == [
            "What is paternity leave?", "And adoption leave?",
        ]
        response = exchanges[0]["response"]
        assert response["answer"] == "re: What is paternity leave?"
        for key in ("provider", "model", "tokens_used", "jev"):
            assert response[key] == first[key], key
        assert response["tokens_used"] == 12
        assert response["results"] == [{
            "text": "Partners receive 4 weeks.",
            "similarity": 0.8,
            "keyword_score": 0.5,
            "rerank_score": 3.0,
            "metadata": {"source": "leave.pdf", "page": 3, "document_id": "d1"},
        }]

    def test_saves_only_when_asked(self, client, store):
        for extra in ({}, {"save": False}, {"save": "yes"}):
            body = client.post("/api/chat", json={"question": "What is leave?", **extra}).get_json()
            assert "saved" not in body
        assert store.list() == []

    def test_failed_answers_are_not_saved(self, client, pipeline, store):
        pipeline.error = "429 rate limit"
        body = ask(client).get_json()
        assert body["saved"] is False and body["warning"]
        assert store.list() == []

    def test_a_storage_problem_does_not_cost_the_answer(self, client, store, monkeypatch):
        monkeypatch.setattr(store, "add_exchange", lambda *a: 1 / 0)
        response = ask(client)
        assert response.status_code == 200
        assert response.get_json()["answer"] == "re: What is paternity leave?"
        assert response.get_json()["saved"] is False

    @pytest.mark.parametrize("bad", ["a/b", "a b", "../x", "é"])
    def test_ids_must_fit_in_an_address(self, client, store, bad):
        assert ask(client, session_id=bad).status_code == 400
        assert store.list() == []

    def test_deletes_a_chat_and_forgets_it(self, client, pipeline):
        ask(client, session_id="s1")
        assert client.delete("/api/conversations/s1").status_code == 200
        assert client.get("/api/conversations/s1").status_code == 404
        assert client.delete("/api/conversations/s1").status_code == 404

        ask(client, "And adoption leave?", session_id="s1")
        assert pipeline.histories[-1] is None
