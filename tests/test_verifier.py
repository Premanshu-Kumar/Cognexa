"""
Phase 3 — Verify Step Tests
============================
Covers the figures check, the LLM check, and how JEV retries or declines.
Uses a scripted fake LLM, so no API key is needed.

Run:
    pytest tests/test_verifier.py -v
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.orchestrator import JEVOrchestrator
from backend.agents.verifier import AnswerVerifier, check_figures, extract_figures
from backend.rag import embeddings
from backend.rag.generation import Generator, is_refusal
from backend.rag.pipeline import IndexingPipeline
from evaluation import verify
from evaluation.run import index_corpus
from tests.test_documents import FakeModel

SOURCE = (
    "[Source: leave.pdf, page 7]\n"
    "Employees get 22 days of annual leave. Claims above INR 6,00,000 need form FIN-204.\n"
    "Core hours are 11:00 to 16:00. Reviews happen after 30, 90 and 150 days."
)


# ═══════════════════════════════════════════════════════════
# Figures check
# ═══════════════════════════════════════════════════════════

class TestFigures:
    @pytest.mark.parametrize("text, expected", [
        ("₹6 lakh", (600000, "inr")),
        ("Rs. 6,00,000", (600000, "inr")),
        ("600,000 rupees", (600000, "inr")),
        ("one year", (12, "month")),
        ("twenty-two working days", (22, "day")),
        ("a 48-hour deadline", (2880, "minute")),
        ("12.5 per cent", (12.5, "percent")),
        ("4 pm", (960, "clock")),
    ])
    def test_formats(self, text, expected):
        [figure] = extract_figures(text)
        assert (figure.value, figure.unit) == expected

    def test_things_that_are_not_figures(self):
        assert extract_figures("1. One of the forms is FIN-204, for G5") == []

    @pytest.mark.parametrize("answer", [
        "You get twenty-two days of leave.",
        "Claims over ₹600,000 need FIN-204.",
        "Core hours: 11 am to 4 pm.",
        "Claims above INR\u202f600,000 need FIN\u2011204.",
        "Reviews happen after a 30\u2011day and a 90\u2011day period.",
        "Reviews happen after 30 days and after 90 days.",
        "1. Employees get 22 days of leave.\n2. Claims need FIN-204.",
    ])
    def test_supported(self, answer):
        assert check_figures(answer, SOURCE) == []

    @pytest.mark.parametrize("answer, wrong", [
        ("You get 25 days of leave.", "25 days"),
        ("You get 22 weeks of leave.", "22 weeks"),
        ("Core hours start at 9 am.", "9 am"),
        ("Claims need form FIN-240.", "fin-240"),
        ("Employees get 7 days of leave.", "7 days"),  # 7 is only the page number
        ("Claims above INR 22 need a form.", "INR 22"),  # 22 is about leave
    ])
    def test_unsupported(self, answer, wrong):
        [problem] = check_figures(answer, SOURCE)
        assert f'"{wrong}"' in problem

    def test_short_answer_without_a_subject(self):
        question = "How long can new fathers stay home?"
        source = "Partners receive 4 weeks of paid paternity leave."
        assert check_figures("4 weeks.", source, asked=question) == []
        assert check_figures("5 weeks.", source, asked=question)

    def test_counting_its_own_points_is_not_a_claim(self):
        assert check_figures("You have two options for leave.", SOURCE) == []

    def test_user_duration_in_other_units(self):
        question = "It's been three months since my trip"
        source = "Trip claims submitted after 60 days are rejected."
        answer = "Your trip was {} ago, past the 60-day limit."
        assert check_figures(answer.format("90 days"), source, asked=question) == []
        assert check_figures(answer.format("80 days"), source, asked=question)
        # Only the user's own figures: the rule itself must be quoted exactly
        assert check_figures("Trip claims close after 2 months.", source)

    def test_figures_from_the_user_may_be_repeated(self):
        answer = "For 40 days you would need approval."
        assert check_figures(answer, SOURCE)
        assert check_figures(answer, SOURCE, asked="Can I take 40 days?") == []


# ═══════════════════════════════════════════════════════════
# A scripted LLM
# ═══════════════════════════════════════════════════════════

class FakeLLM:
    """Returns the given replies in order; an exception is raised instead."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, messages, **kwargs):
        self.requests.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
            usage=SimpleNamespace(total_tokens=10),
        )


OK = '{"unsupported": []}'


class TestLLMCheck:
    def test_reports_unsupported_statements(self):
        llm = FakeLLM('```json\n{"unsupported": ["Cash is allowed: not stated"]}\n```')
        result = AnswerVerifier(llm, "m").verify("Q?", "Cash is allowed.", SOURCE)
        assert result.problems == ["Cash is allowed: not stated"]
        assert result.checks == ["figures", "llm"]

    def test_wrong_figure_skips_the_paid_check(self):
        llm = FakeLLM()
        assert not AnswerVerifier(llm, "m").verify("Q?", "You get 99 days.", SOURCE).passed
        assert llm.requests == []

    @pytest.mark.parametrize("reply", [
        "not json", "{}", '{"unsupported": "x"}', RuntimeError("rate limit"),
    ])
    def test_failed_check_is_not_reported_as_done(self, reply):
        result = AnswerVerifier(FakeLLM(reply), "m").verify("Q?", "Fine.", SOURCE)
        assert result.passed
        assert result.checks == ["figures"]

    def test_placeholders_in_documents_are_left_alone(self):
        llm = FakeLLM(OK)
        AnswerVerifier(llm, "m").verify("Q?", "SECRET", "Template: {answer}")
        prompt = llm.requests[0][0]["content"]
        assert "Template: {answer}" in prompt
        assert prompt.count("SECRET") == 1


# ═══════════════════════════════════════════════════════════
# Retry and fallback in the orchestrator
# ═══════════════════════════════════════════════════════════

@pytest.fixture
def ask(tmp_path, monkeypatch):
    """Ask JEV one question, with scripted LLM replies."""
    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
    pipeline = IndexingPipeline(
        persist_directory=str(tmp_path / "store"), llm_provider="stub"
    )
    path = tmp_path / "leave.txt"
    path.write_text("Employees get 22 days of annual leave.")
    pipeline.process_document(str(path))

    def run(*replies, question="How much annual leave do I get?", **options):
        llm = FakeLLM(*replies)
        pipeline.generator = Generator(provider="stub")
        pipeline.generator.provider = "openai"
        pipeline.generator._client = llm
        result = JEVOrchestrator(pipeline=pipeline, **options).orchestrate(question)
        assert llm.replies == []  # every scripted reply was needed
        return result, llm
    return run


class TestOrchestratorVerify:
    def test_good_answer_passes(self, ask):
        result, _ = ask("You get 22 days.", OK)
        assert result["answer"] == "You get 22 days."
        assert result["jev"]["verification"] == {
            "status": "passed", "checks": ["figures", "llm"], "problems": [],
        }
        assert result["tokens_used"] == 20

    def test_wrong_answer_is_corrected(self, ask):
        result, llm = ask("You get 28 days.", "You get 22 days.", OK)
        assert result["answer"] == "You get 22 days."
        assert result["jev"]["verification"]["status"] == "corrected"

        retry = llm.requests[1]
        assert retry[-2] == {"role": "assistant", "content": "You get 28 days."}
        assert '"28 days"' in retry[-1]["content"]

    def test_llm_finding_triggers_a_retry(self, ask):
        found = json.dumps({"unsupported": ["Leave is unpaid: not stated"]})
        result, llm = ask("Leave is unpaid.", found, "You get 22 days.", OK)
        assert result["jev"]["verification"]["status"] == "corrected"
        assert "Leave is unpaid: not stated" in llm.requests[2][-1]["content"]

    def test_declines_when_the_retry_is_wrong_too(self, ask):
        result, _ = ask("You get 28 days.", "You get 29 days.")
        assert is_refusal(result["answer"])
        assert "28" not in result["answer"] and "29" not in result["answer"]
        assert result["jev"]["verification"]["status"] == "rejected"
        assert result["sources"] == ["leave.txt"]  # still shown to the user

    def test_model_may_decline_on_retry(self, ask):
        refusal = "I don't have enough information in the knowledge base to answer that question."
        result, _ = ask("You get 28 days.", refusal)
        assert result["answer"] == refusal
        assert result["jev"]["verification"]["status"] == "rejected"

    def test_declines_when_the_retry_fails(self, ask):
        result, _ = ask("You get 28 days.", RuntimeError("rate limit"))
        assert is_refusal(result["answer"])
        assert result["jev"]["verification"]["status"] == "rejected"

    @pytest.mark.parametrize("question", ["Summarize annual leave", "Compare annual leave rules"])
    def test_other_tools_are_verified_too(self, ask, question):
        result, llm = ask("It is 28 days.", "It is 22 days.", OK, question=question)
        assert result["jev"]["verification"]["status"] == "corrected"
        # The retry repeats the tool's own instructions
        assert llm.requests[1][1] == llm.requests[0][1]

    def test_options(self, ask):
        result, _ = ask("You get 22 days.", verify_with_llm=False)
        assert result["jev"]["verification"]["checks"] == ["figures"]
        result, _ = ask("You get 28 days.", verify=False)
        assert result["jev"]["verification"] == {"status": "skipped", "reason": "disabled"}

    def test_skipped_when_there_is_nothing_to_check(self, ask):
        result, _ = ask(question="Hello")
        assert result["jev"]["verification"]["reason"] == "no sources used"
        result, _ = ask("I don't have enough information.")
        assert result["jev"]["verification"]["reason"] == "no answer given"
        result, _ = ask(RuntimeError("rate limit"))
        assert result["jev"]["verification"]["reason"] == "generation failed"


def test_verify_evaluation_report(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
    pipeline = IndexingPipeline(
        persist_directory=str(tmp_path / "store"), llm_provider="stub"
    )
    index_corpus(pipeline, tmp_path)
    rows = verify.check_answers(pipeline, AnswerVerifier())
    assert all(r["correct"] for r in rows if r["kind"] == "wrong code or address")
    assert "| wrong figure | caught |" in verify.render(rows)
