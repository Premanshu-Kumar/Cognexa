"""
Streaming Tests
================
Checks that an answer can be followed while it is written, that a draft is
never passed off as the answer, and that nothing changes without streaming.

Run:
    pytest tests/test_streaming.py -v
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from types import SimpleNamespace as NS

import httpx
import pytest
from flask import Flask
from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.orchestrator import JEVOrchestrator
from backend.api.routes import api_bp
from backend.conversations import ConversationStore
from backend.rag.generation import Generator
from backend.rag.pipeline import IndexingPipeline

CONTEXT = "Employees get 22 days of annual leave."
GOOD, BAD = "You get 22 days.", "You get 99 days."
OK = '{"unsupported": []}'


# ═══════════════════════════════════════════════════════════
# What Groq and OpenAI send
# ═══════════════════════════════════════════════════════════

def server_sent(*chunks):
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


def piece(**delta):
    return {"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


USAGE = {**piece(), "choices": [],
         "usage": {"prompt_tokens": 1, "completion_tokens": 6, "total_tokens": 7}}


@pytest.fixture
def groq(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    sent, reply = [], {"status": 200, "body": ""}

    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(reply["status"], text=reply["body"],
                              headers={"content-type": "text/event-stream"})

    generator = Generator(groq_api_key="test")
    generator._client = OpenAI(
        api_key="test", base_url="https://api.groq.com/openai/v1", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    return generator, sent, reply


def test_pieces_are_passed_on_and_add_up(groq):
    generator, sent, reply = groq
    reply["body"] = server_sent(
        piece(role="assistant", content=""), piece(reasoning="Let me see"),
        piece(content="\nYou get "), piece(content="22 days."), USAGE,
    )
    events = []
    result = generator.generate("Q?", CONTEXT, ["a"], on_event=events.append)
    assert events == [
        {"type": "status", "status": "writing"},
        {"type": "text", "text": "\nYou get "},
        {"type": "text", "text": "22 days."},
    ]
    assert (result["answer"], result["tokens_used"]) == (GOOD, 7)
    assert sent[0]["stream"] is True
    assert sent[0]["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("status, body", [
    (429, "rate limit reached"),
    (200, server_sent(piece(content="You get "), {"error": {"message": "overloaded"}})),
])
def test_failure_before_or_during_an_answer_is_reported(groq, status, body):
    generator, _, reply = groq
    reply.update(status=status, body=body)
    result = generator.generate("Q?", CONTEXT, ["a"], on_event=lambda event: None)
    assert result["error"]
    assert result["answer"].startswith("Sorry")


# ═══════════════════════════════════════════════════════════
# The endpoint, with a scripted LLM
# ═══════════════════════════════════════════════════════════

class FakeLLM:
    """Gives the replies in order, word by word when asked to stream."""

    def __init__(self):
        self.replies = []
        self.chat = NS(completions=self)
        self.go_on = threading.Event()
        self.go_on.set()

    def create(self, messages, stream=False, **kwargs):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if not stream:
            return NS(choices=[NS(message=NS(content=reply))], usage=NS(total_tokens=10))
        return self._stream(reply)

    def _stream(self, reply):
        llm = self

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __iter__(self):
                for word in reply.split(" "):
                    yield NS(choices=[NS(delta=NS(content=word + " "))], usage=None)
                    llm.go_on.wait(20)
                yield NS(choices=[], usage=NS(total_tokens=10))

        return Stream()


class Pipeline:
    """The real question answering, without a document index."""
    query = IndexingPipeline.query
    top_k, min_similarity = 5, 0.0

    def __init__(self, llm):
        hit = {"text": CONTEXT, "similarity": 0.9,
               "metadata": {"source": "leave.pdf", "page": 3, "document_id": "d1"}}
        self.retriever = NS(retrieve=lambda **kwargs: {
            "context": CONTEXT, "sources": ["leave.pdf"], "results": [hit],
        })
        self.generator = Generator(groq_api_key="test", provider="groq")
        self.generator._client = llm


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def store(tmp_path):
    return ConversationStore(str(tmp_path / "chats.db"))


@pytest.fixture
def app(llm, store):
    app = Flask(__name__)
    app.config["PIPELINE"] = Pipeline(llm)
    app.config["ORCHESTRATOR"] = JEVOrchestrator(pipeline=app.config["PIPELINE"])
    app.config["CONVERSATIONS"] = store
    app.register_blueprint(api_bp)
    return app


def ask(app, question="How much annual leave?", **extra):
    return app.test_client().post("/api/chat", json={"question": question, **extra})


def stream(app, *replies, **extra):
    """Return the events as short strings, and the last one."""
    app.config["PIPELINE"].generator._client.replies = list(replies)
    response = ask(app, stream=True, **extra)
    assert response.status_code == 200
    assert response.mimetype == "application/x-ndjson"
    events = [json.loads(line) for line in response.text.splitlines()]
    short = []
    for event in events[:-1]:
        if event["type"] == "status":
            short.append(event["status"].upper())
        elif short[-1].isupper():
            short.append(event["text"])
        else:
            short[-1] += event["text"]
    return [part.strip() for part in short], events[-1]


def test_draft_is_shown_then_checked(app):
    events, last = stream(app, GOOD, OK)
    assert events == ["WRITING", GOOD, "CHECKING"]
    assert last["type"] == "done"
    assert last["response"]["answer"] == GOOD
    assert last["response"]["jev"]["verification"]["status"] == "passed"
    assert last["response"]["tokens_used"] == 20


def test_wrong_draft_is_replaced(app):
    events, last = stream(app, BAD, GOOD, OK)
    assert events == ["WRITING", BAD, "CHECKING", "REWRITING", GOOD, "CHECKING"]
    assert last["response"]["answer"] == GOOD
    assert last["response"]["jev"]["verification"]["status"] == "corrected"


def test_rejected_drafts_are_not_the_answer(app):
    _, last = stream(app, BAD, BAD)
    assert last["response"]["jev"]["verification"]["status"] == "rejected"
    assert "99" not in last["response"]["answer"]


def test_same_response_as_without_streaming(app, llm):
    _, last = stream(app, GOOD, OK, include_chunks=True, session_id="a")
    llm.replies = [GOOD, OK]
    whole = ask(app, include_chunks=True, session_id="b").get_json()
    for body in (whole, last["response"]):
        body.pop("session_id")
        body["jev"].pop("orchestration_time_ms")
    assert whole == last["response"]


def test_works_without_jev(app):
    app.config["ORCHESTRATOR"] = None
    events, last = stream(app, GOOD)
    assert events == ["WRITING", GOOD]
    assert last["response"]["answer"] == GOOD


def test_small_talk_has_no_draft(app):
    events, last = stream(app, question="Hello!")
    assert events == []
    assert last["response"]["jev"]["intent"] == "greeting"


def test_failed_answer_ends_with_a_warning(app, store):
    events, last = stream(app, RuntimeError("Error code: 429"), save=True, session_id="a")
    assert events == ["WRITING"]
    assert "429" in last["response"]["warning"]
    assert store.list() == []


def test_unexpected_error_ends_the_stream(app, monkeypatch):
    monkeypatch.setattr(app.config["ORCHESTRATOR"], "orchestrate", lambda **kwargs: 1 / 0)
    assert stream(app)[1] == {"type": "error", "error": "Chat failed"}


def test_invalid_request_is_refused_as_before(app):
    response = ask(app, question=" ", stream=True)
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_answer_is_saved_even_if_the_reader_leaves(app, llm, store):
    llm.replies = [GOOD, OK]
    llm.go_on.clear()
    response = ask(app, stream=True, save=True, session_id="a")
    pieces = iter(response.response)
    assert b"writing" in next(pieces) and b"You" in next(pieces)
    response.close()
    assert store.list() == []
    llm.go_on.set()
    deadline = time.time() + 10
    while not store.list() and time.time() < deadline:
        time.sleep(0.02)
    assert store.get("a")["exchanges"][0]["response"]["answer"] == GOOD
