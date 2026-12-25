"""
Full Answer Test
=================
Checks that evaluation.full can stop at any point without losing or spoiling
an answer, and that its report claims no more than was judged.

Run:
    pytest tests/test_full_evaluation.py -v
"""

from __future__ import annotations

import json
import os
import sys

import httpx
import openai
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.rag import embeddings
from backend.rag.pipeline import IndexingPipeline
from evaluation import full, metrics, run
from tests.test_documents import FakeModel

CHECK_OK = '{"unsupported": []}'
SETTINGS = {"llm": "m (groq)", "temperature": 0.2}


class Service:
    """Stands in for Groq. ``replies`` are texts, errors, or (status, headers)."""

    def __init__(self):
        self.replies = []
        self.sent = 0
        self.left = None  # requests left today

    def respond(self, request):
        self.sent += 1
        reply = self.replies.pop(0) if self.replies else self.answer(request)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, tuple):
            status, headers = reply
            return httpx.Response(status, headers=headers, json={"error": {"message": "no"}})
        headers = {}
        if self.left is not None:
            self.left -= 1
            headers["x-ratelimit-remaining-requests"] = str(self.left)
        return httpx.Response(200, headers=headers, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    @staticmethod
    def answer(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        return CHECK_OK if '"unsupported"' in prompt else "It is in the policy."


@pytest.fixture
def service():
    return Service()


@pytest.fixture
def client(service):
    """A patient client that records its pauses instead of sleeping."""
    pauses = []
    patient = full.PatientClient(openai.OpenAI(
        api_key="test", base_url="https://api.groq.com/openai/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(service.respond)),
    ), sleep=pauses.append)
    patient.pauses = pauses
    return patient


def send(client):
    reply = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "Q?"}])
    return reply.choices[0].message.content


def record(**changes):
    return {
        "id": "direct-01", "category": "direct", "question": "How much leave?",
        "intent": "rag_query", "predicted_intent": "rag_query", "pages": [["a.pdf", 1]],
        "facts": [["22 days"]], "retrieved": [["b.pdf", 1, 0.9, False], ["a.pdf", 1, 0.8, False]],
        "context": "", "answer": "You get 22 days.", "error": None,
        "verification": {"status": "passed"}, "latency_ms": 1500, "tokens_used": 2000,
        "requests": 2, "date": "2026-12-25", "code": "v1", **changes,
    }


class TestPatientClient:
    def test_waits_out_short_limits(self, service, client):
        service.replies = [(429, {"retry-after": "7"}), httpx.ConnectError("lost"), (503, {}), "yes"]
        assert send(client) == "yes"
        assert client.pauses == [7, 4, 8]
        assert client.requests == 1 and client.problem is None

    @pytest.mark.parametrize("reply", [(429, {"retry-after": "864"}), (401, {})])
    def test_gives_up_when_waiting_is_no_use(self, service, client, reply):
        service.replies = [reply]
        with pytest.raises(openai.OpenAIError):
            send(client)
        assert client.pauses == [] and client.problem is not None

    def test_does_not_wait_forever(self, service, client):
        service.replies = [(429, {"retry-after": "1"})] * 99
        with pytest.raises(openai.RateLimitError):
            send(client)
        assert service.sent == full.ATTEMPTS and client.problem is not None

    def test_a_failure_of_the_model_is_not_a_refusal(self, service, client):
        service.replies = [(400, {})]
        with pytest.raises(openai.BadRequestError):
            send(client)
        assert client.problem is None and client.requests == 1


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    pipeline = IndexingPipeline(
        persist_directory=str(tmp_path / "store"), llm_provider="groq", groq_api_key="test",
    )
    run.index_corpus(pipeline, tmp_path)
    return pipeline


class TestAsking:
    QUESTIONS = [q for q in run.load_questions() if q["category"] == "direct"][:4]

    def ask(self, pipeline, client, records, questions=None):
        saved = []
        reason = full.ask_all(
            pipeline, client, questions or self.QUESTIONS, records,
            save=lambda: saved.append(len(records)),
        )
        return reason, saved

    def test_saves_after_every_answer(self, pipeline, client):
        records = {}
        reason, saved = self.ask(pipeline, client, records)
        assert reason == "" and saved == [1, 2, 3, 4]
        first = records[self.QUESTIONS[0]["id"]]
        assert first["answer"] == "It is in the policy."
        assert first["verification"]["status"] == "passed"
        assert first["requests"] == 2 and first["tokens_used"] == 4

    @pytest.mark.parametrize("before", [
        ["Answer.", CHECK_OK],                # while answering the second question
        ["Answer.", CHECK_OK, "Answer."],     # while checking it
        ["Answer.", CHECK_OK, "You get 99999 days."],  # while correcting it
    ])
    def test_a_refusal_never_becomes_an_answer(self, service, pipeline, client, before):
        service.replies = [*before, (429, {"retry-after": "864"})]
        records = {}
        reason, saved = self.ask(pipeline, client, records)
        assert "refused" in reason
        assert saved == [1] and list(records) == [self.QUESTIONS[0]["id"]]

    def test_stops_before_a_question_it_may_not_finish(self, service, pipeline, client):
        service.left = 7
        records = {}
        reason, _ = self.ask(pipeline, client, records)
        assert "3 requests left" in reason
        assert len(records) == 2 and service.sent == 4

    def test_waiting_does_not_count_as_answer_time(self, service, pipeline, client, monkeypatch):
        clock = [0.0]
        monkeypatch.setattr(full.time, "perf_counter", lambda: clock[0])
        client._sleep = lambda pause: clock.__setitem__(0, clock[0] + pause)
        service.replies = [(429, {"retry-after": "60"}), "Answer.", CHECK_OK]
        records = {}
        self.ask(pipeline, client, records, self.QUESTIONS[:1])
        assert clock[0] == 60
        assert records[self.QUESTIONS[0]["id"]]["latency_ms"] == 0

    def test_edited_questions_are_asked_again(self):
        question = self.QUESTIONS[0]
        records = {question["id"]: record(**question)}
        assert full.is_done(question, records)
        assert not full.is_done({**question, "question": "Edited?"}, records)
        assert not full.is_done(self.QUESTIONS[1], records)

    def test_order_is_fixed_and_complete(self):
        questions = run.load_questions()
        order = full.in_order(questions)
        assert order == full.in_order(questions) != questions
        assert sorted(q["id"] for q in order) == sorted(q["id"] for q in questions)


class TestVerdict:
    @pytest.mark.parametrize("changes, expected", [
        ({}, "right"),
        ({"answer": "You get twenty-two days."}, "to read"),
        ({"answer": "I don't have enough information."}, "wrong"),
        ({"answer": "Sorry", "error": "400"}, "wrong"),
        ({"facts": []}, "to read"),
        ({"pages": [], "facts": [], "answer": "I don't have enough information."}, "right"),
        ({"pages": [], "facts": [], "answer": "The policy doesn't mention it."}, "to read"),
        ({"category": "chat", "pages": [], "facts": [], "intent": "greeting",
          "predicted_intent": "greeting", "answer": "Hello!"}, "right"),
        ({"category": "chat", "pages": [], "facts": [], "intent": "greeting"}, "wrong"),
    ])
    def test_only_clear_cases_are_judged(self, changes, expected):
        assert full.verdict(record(**changes), {}) == expected

    def test_a_mark_counts_only_for_the_answer_that_was_read(self):
        read = record(answer="You get twenty-two days.")
        reviews = {"direct-01": {
            "answer": full.fingerprint(read["answer"]), "verdict": "right", "note": "same",
        }}
        assert full.verdict(read, reviews) == "right"
        assert full.verdict(record(answer="You get two days."), reviews) == "to read"


class TestReport:
    def test_unread_answers_give_a_range(self):
        records = [record(), record(id="direct-02", answer="Three weeks.")]
        report = full.render(SETTINGS, records, {}, total=153)
        assert "**Asked:** 2 of 153 questions, 2026-12-25. They are asked in random order" in report
        assert "**Right answers:** 1 to 2 of 2 (50% to 100%)" in report
        assert "**Still to read:** 1" in report
        assert "Margin" not in report
        assert "Needed: a.pdf page 1, ranked 2 by the search." in report

    def test_finished_report(self):
        records = [record(id=f"direct-{i:02}") for i in range(19)]
        records += [record(id="direct-19", answer="I don't have enough information.",
                           retrieved=[], date="2026-12-28", code="v2")]
        report = full.render(SETTINGS, records, {}, total=20)
        assert "**Asked:** 20 of 20 questions, 2026-12-25 to 2026-12-28\n" in report
        assert "**Right answers:** 19 of 20 (95%)" in report
        assert "**Margin:** 76% to 99%" in report
        assert "2 versions answered" in report
        assert "| passed | 19 | 1 | 0 |" in report
        assert "1.5 seconds (median)" in report
        assert "Needed: a.pdf page 1, not found by the search." in report
        assert "To read" not in report.split("# Wrong answers")[1]
        assert full.render_all(records, {}).count("\n## ") == 20

    def test_interval(self):
        assert metrics.interval(19, 20) == pytest.approx((0.764, 0.991), abs=0.001)
        assert metrics.interval(20, 20)[1] == pytest.approx(1)


class TestCommand:
    @pytest.fixture(autouse=True)
    def files(self, tmp_path, monkeypatch, service, pipeline):
        monkeypatch.setattr(full, "PROGRESS", tmp_path / "results" / "full.json")
        monkeypatch.setattr(full, "REVIEWS", tmp_path / "reviews.json")
        monkeypatch.setattr(full, "index_corpus", lambda *args: None)
        monkeypatch.setattr(full, "build_pipeline", lambda folder: pipeline)
        monkeypatch.setattr(full.logging, "disable", lambda level: None)
        pipeline.generator._client = openai.OpenAI(
            api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(service.respond)),
        )
        self.original = pipeline.generator._client
        self.folder = tmp_path / "results"
        self.pipeline = pipeline

    def run(self, *args):
        self.pipeline.generator._client = self.original
        full.main(list(args))
        return json.loads((self.folder / "full.json").read_text(encoding="utf-8"))["records"]

    def test_continues_where_it_stopped(self, service):
        first = self.run("--questions", "3")
        sent = service.sent
        second = self.run("--questions", "2")
        assert len(first) == 3 and len(second) == 5
        assert {k: second[k] for k in first} == first
        assert service.sent - sent <= 4  # only the two new ones
        assert "**Asked:** 5 of 153" in (self.folder / "full.md").read_text(encoding="utf-8")

    def test_answers_with_other_settings_are_not_mixed(self, capsys):
        self.run("--questions", "1")
        self.pipeline.top_k = 3
        with pytest.raises(SystemExit):
            self.run("--questions", "1")
        assert "top_k" in capsys.readouterr().err
        assert len(self.run("--restart", "--questions", "2")) == 2
        old = json.loads((self.folder / "full-old.json").read_text(encoding="utf-8"))
        assert len(old["records"]) == 1

    def test_marking_an_answer(self, service):
        records = self.run("--questions", "8")
        unread = next(i for i, r in records.items() if full.verdict(r, {}) == "to read")
        sent = service.sent
        self.run("--mark", unread, "wrong", "no figure given")
        report = (self.folder / "full.md").read_text(encoding="utf-8")
        assert "Read, and marked wrong: no figure given" in report
        assert service.sent == sent
        for bad in (["nope-1", "right", "x"], [unread, "maybe", "x"], [unread, "right", " "]):
            with pytest.raises(SystemExit):
                self.run("--mark", *bad)
