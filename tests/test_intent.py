"""
Phase 3 — Intent Detection Tests
==================================
Tests for the IntentDetector (heuristic mode).

Run:
    pytest tests/test_intent.py -v
"""

from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.intent import Intent, IntentDetector, IntentResult


@pytest.fixture
def detector():
    """IntentDetector in heuristic-only mode (no LLM)."""
    return IntentDetector(use_llm=False)


# ═══════════════════════════════════════════════════════════
# Greeting detection
# ═══════════════════════════════════════════════════════════

class TestGreetingIntent:
    @pytest.mark.parametrize("query", [
        "Hello",
        "Hi there",
        "Hey!",
        "Good morning",
        "Good afternoon!",
        "Thanks",
        "Thank you so much",
        "Bye",
        "Goodbye",
    ])
    def test_greeting_detected(self, detector, query):
        result = detector.detect(query)
        assert result.intent == Intent.GREETING
        assert result.confidence >= 0.8
        assert result.method == "heuristic"


# ═══════════════════════════════════════════════════════════
# Summarize detection
# ═══════════════════════════════════════════════════════════

class TestSummarizeIntent:
    @pytest.mark.parametrize("query", [
        "Summarize the leave policy",
        "Give me a summary of the handbook",
        "What are the key points of the document?",
        "TLDR of the onboarding guide",
        "Provide an overview of benefits",
    ])
    def test_summarize_detected(self, detector, query):
        result = detector.detect(query)
        assert result.intent == Intent.SUMMARIZE
        assert result.confidence >= 0.8


# ═══════════════════════════════════════════════════════════
# Compare detection
# ═══════════════════════════════════════════════════════════

class TestCompareIntent:
    @pytest.mark.parametrize("query", [
        "Compare annual leave and sick leave",
        "What is the difference between maternity and paternity leave?",
        "How does the old policy differ from the new one?",
        "Contrast Plan A versus Plan B",
    ])
    def test_compare_detected(self, detector, query):
        result = detector.detect(query)
        assert result.intent == Intent.COMPARE
        assert result.confidence >= 0.8


# ═══════════════════════════════════════════════════════════
# Out-of-scope detection
# ═══════════════════════════════════════════════════════════

class TestOutOfScopeIntent:
    @pytest.mark.parametrize("query", [
        "Write me a Python script",
        "Generate an image of a cat",
        "Translate this to French",
        "What is the weather today?",
    ])
    def test_out_of_scope_detected(self, detector, query):
        result = detector.detect(query)
        assert result.intent == Intent.OUT_OF_SCOPE
        assert result.confidence >= 0.75


# ═══════════════════════════════════════════════════════════
# RAG query detection
# ═══════════════════════════════════════════════════════════

class TestRAGQueryIntent:
    @pytest.mark.parametrize("query", [
        "How many annual leave days do employees get?",
        "What is the maternity leave policy?",
        "Explain the sick leave rules",
        "Tell me about the company benefits",
        "When can employees carry forward leave?",
    ])
    def test_rag_query_detected(self, detector, query):
        result = detector.detect(query)
        assert result.intent == Intent.RAG_QUERY
        assert result.confidence >= 0.6


# ═══════════════════════════════════════════════════════════
# Greetings mixed with requests, and document questions that
# share words with unsupported requests
# ═══════════════════════════════════════════════════════════

class TestMixedQueries:
    @pytest.mark.parametrize("query, expected", [
        ("Hi, how many leave days do I get?", Intent.RAG_QUERY),
        ("Good morning! What is the sick leave policy?", Intent.RAG_QUERY),
        ("Hello, leave policy", Intent.RAG_QUERY),
        ("Hi-tech equipment allowance", Intent.RAG_QUERY),
        ("Thanks! How many sick days are there?", Intent.RAG_QUERY),
        ("Thanks for the summary. What about sick leave?", Intent.RAG_QUERY),
        ("Hey, summarize the handbook", Intent.SUMMARIZE),
        ("Hi, compare sick and annual leave", Intent.COMPARE),
        ("Hi, write me a poem", Intent.OUT_OF_SCOPE),
        ("Hi John", Intent.GREETING),
        ("Hello, how are you?", Intent.GREETING),
        ("What's up?", Intent.GREETING),
        ("Thanks for the summary!", Intent.GREETING),
        ("Thanks, that was very helpful", Intent.GREETING),
    ])
    def test_greeting_does_not_hide_request(self, detector, query, expected):
        assert detector.detect(query).intent == expected

    @pytest.mark.parametrize("query, expected", [
        ("What is the weather policy for remote staff?", Intent.RAG_QUERY),
        ("What is the weather allowance?", Intent.RAG_QUERY),
        ("What is the cryptocurrency policy?", Intent.RAG_QUERY),
        ("What is the weather?", Intent.OUT_OF_SCOPE),
        ("What's the weather like in Delhi?", Intent.OUT_OF_SCOPE),
        ("What is the stock price of Apple?", Intent.OUT_OF_SCOPE),
    ])
    def test_live_data_vs_documents(self, detector, query, expected):
        assert detector.detect(query).intent == expected


# ═══════════════════════════════════════════════════════════
# LLM-based detection (fake client)
# ═══════════════════════════════════════════════════════════

class TestLLMIntent:
    @staticmethod
    def _detector(reply):
        client = MagicMock()
        client.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content=reply))
        ]
        return client, IntentDetector(
            llm_client=client, llm_model="test-model", use_llm=True
        )

    def test_llm_classifies_ambiguous_query(self):
        client, detector = self._detector(
            '{"intent": "summarize", "confidence": 0.9, "reasoning": "x"}'
        )
        result = detector.detect("leave {policy} gist")

        assert result.method == "llm"
        assert result.intent == Intent.SUMMARIZE
        call = client.chat.completions.create.call_args.kwargs
        assert call["model"] == "test-model"
        assert 'User query: "leave {policy} gist"' in call["messages"][0]["content"]

    def test_bad_llm_reply_falls_back(self):
        _, detector = self._detector("not json")
        result = detector.detect("leave policy")
        assert result.method == "heuristic"
        assert result.intent == Intent.RAG_QUERY


# ═══════════════════════════════════════════════════════════
# Clarification detection
# ═══════════════════════════════════════════════════════════

class TestClarificationIntent:
    def test_empty_query(self, detector):
        result = detector.detect("")
        assert result.intent == Intent.CLARIFICATION
        assert result.confidence >= 0.9

    def test_very_short_query(self, detector):
        result = detector.detect("ab")
        assert result.intent == Intent.CLARIFICATION
        assert result.confidence >= 0.8

    def test_none_query(self, detector):
        result = detector.detect(None)
        assert result.intent == Intent.CLARIFICATION


# ═══════════════════════════════════════════════════════════
# IntentResult
# ═══════════════════════════════════════════════════════════

class TestIntentResult:
    def test_to_dict(self):
        r = IntentResult(
            intent=Intent.RAG_QUERY,
            confidence=0.85,
            method="heuristic",
            reasoning="test",
        )
        d = r.to_dict()
        assert d["intent"] == "rag_query"
        assert d["confidence"] == 0.85
        assert d["method"] == "heuristic"
        assert d["reasoning"] == "test"
