"""
Limit Tests
============
Checks that nobody gets past the question limits, that only answers from the
AI count, and that too many new accounts are refused.

Run:
    pytest tests/test_limits.py -v
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend import app as app_module
from backend import limits as limits_module
from backend.accounts import AccountStore, TooManyAccounts
from backend.agents.orchestrator import JEVOrchestrator
from backend.config import settings
from backend.limits import DAY, LimitReached, QuestionLimits

PASSWORD = "correct horse"
ADMIN = {"id": 1, "admin": True}
QUESTION = "How many leave days do employees get?"


class FakePipeline:
    """Answers as if it had asked the AI, unless the question says otherwise."""

    provider = "groq"

    def __init__(self, **kwargs):
        self.generator = SimpleNamespace(provider=self.provider, model_name="m", _client=None)
        self.asked = 0

    def query(self, question, **kwargs):
        self.asked += 1
        if "crash" in question:
            raise RuntimeError("broken")
        found = "nothing" not in question
        return {
            "success": True, "question": question, "answer": "25 days.", "sources": [],
            "results": [{"text": "25 days", "metadata": {"source": "a.pdf"}}] if found else [],
            "result_count": int(found), "provider": "groq", "model": "m", "tokens_used": None,
            "error": "Error code: 429" if "busy" in question else None,
        }


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "chats.db")


@pytest.fixture
def make_app(tmp_path, path, monkeypatch):
    """Builds the real app, without its search models."""
    monkeypatch.setattr(app_module, "IndexingPipeline", FakePipeline)
    monkeypatch.setattr(app_module, "JEVOrchestrator",
                        lambda pipeline, **kwargs: JEVOrchestrator(pipeline=pipeline, verify=False))
    monkeypatch.setattr(settings, "CONVERSATIONS_DB", path)
    monkeypatch.setattr(settings, "UPLOAD_FOLDER", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "VECTORSTORE_DIR", str(tmp_path / "vectors"))

    def make(per_person=2, together=None, accounts=None, **changes):
        changes.update(QUESTIONS_PER_PERSON=per_person, QUESTIONS_TOGETHER=together,
                       NEW_ACCOUNTS_PER_DAY=accounts)
        for name, value in changes.items():
            monkeypatch.setattr(settings, name, value)
        return app_module.create_app()
    return make


def join(app, name):
    """A new browser in which this person has just signed up."""
    client = app.test_client()
    response = client.post("/api/account", json={"name": name, "password": PASSWORD})
    assert response.status_code == 201, response.get_json()
    return client


def ask(client, question=QUESTION, **options):
    return client.post("/api/chat", json={"question": question, **options})


def left(client):
    questions = client.get("/api/account").get_json()["questions"]
    return questions and questions["left"]


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(time=1_000_000.0)
    monkeypatch.setattr(limits_module, "time", SimpleNamespace(time=lambda: now.time))
    return now


@pytest.fixture
def people(path):
    """The IDs of two people who aren't the admin."""
    store = AccountStore(path)
    store.create("Admin", PASSWORD)
    return [store.create(name, PASSWORD) for name in ("Asha", "Ben")]


class TestAskingQuestions:
    def test_one_person_cannot_use_everything(self, make_app):
        app = make_app(per_person=2)
        admin, asha, ben = join(app, "Admin"), join(app, "Asha"), join(app, "Ben")
        assert [ask(asha).status_code for _ in range(3)] == [200, 200, 429]
        error = ask(asha).get_json()["error"]
        assert error == (
            "Your 2 questions are used up for now. You can ask the next one in about 24 hours."
        )
        assert app.config["PIPELINE"].asked == 2  # refused before anything is asked
        assert (left(asha), left(ben)) == (0, 2)
        assert ask(ben).status_code == 200

    def test_the_admin_always_can(self, make_app):
        app = make_app(per_person=1, together=1)
        admin, asha = join(app, "Admin"), join(app, "Asha")
        assert ask(asha).status_code == 200
        assert {ask(admin).status_code for _ in range(4)} == {200}
        assert left(admin) is None

    def test_everyone_together(self, make_app):
        app = make_app(per_person=2, together=3)
        admin, asha, ben, cleo = (join(app, name) for name in ("Admin", "Asha", "Ben", "Cleo"))
        ask(admin)  # doesn't count
        assert [ask(person).status_code for person in (asha, asha, ben, ben)] == [200, 200, 200, 429]
        refused = ask(cleo)
        assert refused.status_code == 429
        assert refused.get_json()["error"].startswith("The questions for everyone together are")

    def test_deleting_an_account_does_not_give_questions_back(self, make_app):
        app = make_app(per_person=None, together=1)
        admin, asha, ben = join(app, "Admin"), join(app, "Asha"), join(app, "Ben")
        assert ask(asha).status_code == 200
        assert admin.delete("/api/people/2").status_code == 200
        assert ask(ben).status_code == 429

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("question, counts", [
        (QUESTION, True),
        ("Hello!", False),  # answered without the AI
        ("What does nothing say about leave?", False),  # no passage to ask the AI about
        ("How many leave days when busy?", False),  # the AI had a problem
        ("How many leave days until a crash?", False),
    ])
    def test_only_answers_from_the_ai_count(self, make_app, question, counts, stream):
        app = make_app(per_person=2)
        join(app, "Admin")
        asha = join(app, "Asha")
        response = ask(asha, question, stream=stream)
        response.get_data()  # a streamed answer is finished when all of it has arrived
        assert left(asha) == (1 if counts else 2)

    def test_an_intent_from_the_ai_counts(self, make_app, monkeypatch):
        app = make_app(per_person=2)
        join(app, "Admin")
        asha = join(app, "Asha")
        orchestrate = app.config["ORCHESTRATOR"].orchestrate

        def with_llm_intent(**kwargs):
            result = orchestrate(**kwargs)
            result["jev"]["intent_method"] = "llm"
            return result
        monkeypatch.setattr(app.config["ORCHESTRATOR"], "orchestrate", with_llm_intent)
        assert ask(asha, "Hello!").status_code == 200
        assert left(asha) == 1

    def test_without_jev(self, make_app):
        app = make_app(per_person=1, JEV_ENABLED=False)
        join(app, "Admin")
        asha = join(app, "Asha")
        assert [ask(asha).status_code for _ in range(2)] == [200, 429]

    def test_a_refused_stream_is_an_ordinary_error(self, make_app):
        app = make_app(per_person=0)
        join(app, "Admin")
        response = ask(join(app, "Asha"), stream=True)
        assert (response.status_code, response.mimetype) == (429, "application/json")
        assert json.loads(response.data)["error"] == "Only the admin can ask questions at the moment."

    def test_invalid_questions_do_not_count(self, make_app):
        app = make_app(per_person=2)
        join(app, "Admin")
        asha = join(app, "Asha")
        assert ask(asha, "").status_code == 400
        assert ask(asha, top_k=0).status_code == 400
        assert left(asha) == 2

    def test_no_limits_without_an_ai_service(self, make_app, monkeypatch):
        monkeypatch.setattr(FakePipeline, "provider", "stub")
        app = make_app(per_person=0)
        join(app, "Admin")
        asha = join(app, "Asha")
        assert ask(asha).status_code == 200
        assert left(asha) is None


class TestCounting:
    def test_questions_come_back_one_by_one(self, path, people, clock):
        limits, (asha, _) = QuestionLimits(path, 2, None), people
        limits.take(asha)
        clock.time += 3 * 3600
        limits.take(asha)
        clock.time += 20 * 3600 + 1800  # half an hour before the first one is a day old
        assert limits.state(asha)["message"].endswith("the next one in 30 minutes.")
        with pytest.raises(LimitReached):
            limits.take(asha)
        clock.time += 1800
        assert limits.state(asha)["left"] == 1
        limits.take(asha)
        assert limits.state(asha)["message"].endswith("the next one in about 3 hours.")

    @pytest.mark.parametrize("seconds, text", [
        (1, "in 1 minute"), (61, "in 2 minutes"), (59 * 60, "in 59 minutes"),
        (59 * 60 + 1, "in about 1 hour"), (3601, "in about 2 hours"), (DAY, "in about 24 hours"),
    ])
    def test_the_wait_is_never_too_short(self, seconds, text):
        assert limits_module._in(seconds) == text

    def test_the_limit_that_is_reached_first_is_shown(self, path, people):
        asha, ben = people
        limits = QuestionLimits(path, 3, 4)
        assert limits.state(asha) == {"left": 3, "of": 3, "shared": False, "message": None}
        for _ in range(3):
            limits.take(ben)
        assert limits.state(asha) == {"left": 1, "of": 4, "shared": True, "message": None}

    def test_the_longer_wait_is_shown(self, path, people, clock):
        asha, ben = people
        limits = QuestionLimits(path, 1, 2)
        limits.take(ben)
        clock.time += 3600
        limits.take(asha)
        # Together one comes back after 23 hours, but Asha's own only after 24
        assert limits.state(asha)["message"] == (
            "Your question is used up for now. You can ask the next one in about 24 hours."
        )
        assert limits.state(ben)["message"].endswith("in about 23 hours.")

    def test_no_limits(self, path, people):
        limits = QuestionLimits(path, None, None)
        assert limits.take(people[0]) and limits.state(people[0]) is None
        assert limits.take(ADMIN) is None

    def test_many_at_the_same_moment(self, path, people):
        limits, barrier = QuestionLimits(path, 3, None), threading.Barrier(12)

        def take(_):
            barrier.wait()
            try:
                return bool(limits.take(people[0]))
            except LimitReached:
                return False
        with ThreadPoolExecutor(12) as threads:
            assert sum(threads.map(take, range(12))) == 3

    def test_survives_a_restart_but_not_a_day(self, path, people, clock):
        QuestionLimits(path, 1, None).take(people[0])
        again = QuestionLimits(path, 1, None)
        assert again.state(people[0])["left"] == 0
        clock.time += DAY
        again.take(people[0])
        with sqlite3.connect(path) as db:  # the old one isn't kept
            assert db.execute("SELECT count(*) FROM questions_asked").fetchone() == (1,)

    def test_giving_back_never_fails(self, path, people, tmp_path):
        limits = QuestionLimits(path, 1, None)
        taken = limits.take(people[0])
        limits._path = str(tmp_path)  # a folder can't be opened as a database
        limits.give_back(taken)


class TestNewAccounts:
    def test_too_many_in_a_day(self, make_app):
        app = make_app(accounts=2)
        for name in ("Admin", "Asha", "Ben"):
            join(app, name)
        response = app.test_client().post("/api/account", json={"name": "Cleo", "password": PASSWORD})
        assert response.status_code == 429
        assert "Try again tomorrow" in response.get_json()["error"]
        assert "Set-Cookie" not in response.headers

    def test_older_ones_do_not_count(self, path):
        store = AccountStore(path)
        store.create("Admin", PASSWORD, most_a_day=0)  # the first is always possible
        with pytest.raises(TooManyAccounts):
            store.create("Asha", PASSWORD, most_a_day=0)
        store.create("Asha", PASSWORD, most_a_day=1)
        with sqlite3.connect(path) as db:
            db.execute("UPDATE users SET created_at = '2020-01-01T00:00:00+00:00' WHERE name = 'Asha'")
        store.create("Ben", PASSWORD, most_a_day=1)


class TestSettings:
    @pytest.mark.parametrize("value, limit", [("5", 5), ("0", 0), ("", None), (" ", None), (None, 10)])
    def test_empty_means_no_limit(self, monkeypatch, value, limit):
        monkeypatch.delenv("SOME_LIMIT", raising=False)
        if value is not None:
            monkeypatch.setenv("SOME_LIMIT", value)
        assert settings._limit("SOME_LIMIT", "10") == limit
