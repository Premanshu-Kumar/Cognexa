"""
Phase 3 — Chat Session Tests
=============================
Verifies that conversation memory never crosses sessions, both in the
orchestrator and through POST /api/chat. Uses a fake pipeline, so no
embedding model is loaded.

Run:
    pytest tests/test_sessions.py -v
"""

from __future__ import annotations

import os
import sys

import pytest
from flask import Flask

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.orchestrator import JEVOrchestrator
from backend.api.routes import api_bp


class FakePipeline:
    """Records the conversation history passed with each query."""

    def __init__(self):
        self.histories = []

    def query(self, question, conversation_history=None, **kwargs):
        self.histories.append(conversation_history)
        return {"success": True, "answer": f"re: {question}", "sources": ["a.txt"]}


@pytest.fixture
def pipeline():
    return FakePipeline()


@pytest.fixture
def client(pipeline):
    app = Flask(__name__)
    app.config["PIPELINE"] = pipeline
    app.config["ORCHESTRATOR"] = JEVOrchestrator(pipeline=pipeline)
    app.register_blueprint(api_bp)
    return app.test_client()


class TestOrchestratorSessions:
    def test_session_recalls_only_its_own_turns(self, pipeline):
        orch = JEVOrchestrator(pipeline=pipeline)
        orch.orchestrate("What is my salary?", session_id="alice")
        orch.orchestrate("What is sick leave?", session_id="bob")
        orch.orchestrate("What about bonuses?", session_id="alice")

        assert pipeline.histories[1] is None
        assert pipeline.histories[2] == [
            {"role": "user", "content": "What is my salary?"},
            {"role": "assistant", "content": "re: What is my salary?"},
        ]

    def test_no_session_recalls_nothing(self, pipeline):
        orch = JEVOrchestrator(pipeline=pipeline)
        orch.orchestrate("What is my salary?")
        orch.orchestrate("What about bonuses?")
        assert pipeline.histories == [None, None]

    def test_external_history_takes_priority(self, pipeline):
        orch = JEVOrchestrator(pipeline=pipeline)
        history = [{"role": "user", "content": "earlier"}]
        orch.orchestrate("What is A?", session_id="s")
        orch.orchestrate("What is B?", session_id="s", conversation_history=history)
        assert pipeline.histories[1] == history

    def test_least_recently_used_session_is_dropped(self, pipeline):
        orch = JEVOrchestrator(pipeline=pipeline, max_sessions=2)
        for sid in ("a", "b", "a", "c"):  # "c" evicts "b"
            orch.orchestrate("What is leave?", session_id=sid)
        assert orch.get_status()["memory_stats"]["active_sessions"] == 2

        orch.orchestrate("What is leave?", session_id="a")
        orch.orchestrate("What is leave?", session_id="b")
        assert pipeline.histories[-2] is not None
        assert pipeline.histories[-1] is None


class TestChatEndpointSessions:
    def test_returned_session_id_continues_chat(self, client, pipeline):
        first = client.post("/api/chat", json={"question": "What is leave?"}).get_json()
        client.post("/api/chat", json={
            "question": "What about sick leave?",
            "session_id": first["session_id"],
        })
        assert pipeline.histories[1][0]["content"] == "What is leave?"

    def test_requests_without_session_are_isolated(self, client, pipeline):
        a = client.post("/api/chat", json={"question": "What is my salary?"}).get_json()
        b = client.post("/api/chat", json={"question": "What about bonuses?"}).get_json()
        assert a["session_id"] != b["session_id"]
        assert pipeline.histories == [None, None]

    @pytest.mark.parametrize("bad", ["", "  ", 42, "x" * 129])
    def test_invalid_session_id_rejected(self, client, bad):
        resp = client.post(
            "/api/chat", json={"question": "What is leave?", "session_id": bad}
        )
        assert resp.status_code == 400
