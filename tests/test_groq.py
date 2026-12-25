"""
Groq Provider Tests
====================
Checks what is really sent to Groq, using the OpenAI client with a fake network.

Run:
    pytest tests/test_groq.py -v
"""

from __future__ import annotations

import json
import os
import sys

import httpx
import pytest
from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.intent import Intent, IntentDetector
from backend.agents.verifier import AnswerVerifier
from backend.rag.generation import GROQ_DEFAULT_MODEL, Generator
from evaluation import verify


@pytest.fixture
def groq(monkeypatch):
    """A Groq generator whose requests are recorded instead of sent."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    sent, reply = [], {"content": "22 days", "status": 200}

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append((str(request.url), json.loads(request.content)))
        return httpx.Response(reply["status"], json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": reply["content"]},
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    generator = Generator(groq_api_key="test")
    generator._client = OpenAI(
        api_key="test",
        base_url=generator._client.base_url,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        max_retries=0,
    )
    return generator, sent, reply


@pytest.mark.parametrize("provider", ["auto", "groq"])
def test_openai_default_is_replaced(provider):
    generator = Generator("gpt-3.5-turbo", groq_api_key="test", provider=provider)
    assert generator.provider == "groq"
    assert generator.model_name == GROQ_DEFAULT_MODEL


def test_chosen_model_is_kept():
    generator = Generator("openai/gpt-oss-20b", groq_api_key="test", provider="groq")
    assert generator.model_name == "openai/gpt-oss-20b"


def test_requests_leave_room_for_reasoning(groq):
    generator, sent, reply = groq
    assert generator.generate("Q?", "Leave is 22 days.", ["a"])["answer"] == "22 days"

    reply["content"] = '{"unsupported": []}'
    verifier = AnswerVerifier(generator._client, generator.model_name)
    assert verifier.verify("Q?", "22 days", "Leave is 22 days.").checks == ["figures", "llm"]

    reply["content"] = '{"intent": "summarize", "confidence": 0.9, "reasoning": "x"}'
    detector = IntentDetector(generator._client, generator.model_name, use_llm=True)
    assert detector.detect("leave policy gist").intent == Intent.SUMMARIZE

    assert [body["max_tokens"] for _, body in sent] == [1524, 1000, 650]
    for url, body in sent:
        assert url == "https://api.groq.com/openai/v1/chat/completions"
        assert body["model"] == GROQ_DEFAULT_MODEL
        assert body["reasoning_effort"] == "low"


def test_other_models_get_no_reasoning_option(groq):
    generator, sent, _ = groq
    generator.model_name = "gpt-4o-mini"
    generator.generate("Q?", "Leave is 22 days.", ["a"])
    assert sent[0][1]["max_tokens"] == 1024
    assert "reasoning_effort" not in sent[0][1]


def test_evaluation_stops_when_the_llm_check_fails(groq):
    generator, _, reply = groq
    reply["status"] = 429

    class Pipeline:
        class retriever:
            @staticmethod
            def retrieve(question):
                return {"context": "Employees get 22 days of annual leave."}

    # Only the figures check ran, so the result must not count as an LLM result
    verifier = AnswerVerifier(generator._client, generator.model_name)
    with pytest.raises(SystemExit, match="LLM check failed"):
        verify.check_answers(Pipeline, verifier, uses_llm=True)
