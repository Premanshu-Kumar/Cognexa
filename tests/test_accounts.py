"""
Account Tests
==============
Checks that nothing works without a login, that people can't reach each
other's chats, and that passwords and logins are kept safely.

Run:
    pytest tests/test_accounts.py -v
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend import accounts as accounts_module
from backend import app as app_module
from backend.accounts import AccountError, AccountStore, main
from backend.agents.orchestrator import JEVOrchestrator
from backend.api.login import COOKIE, Attempts
from backend.conversations import ConversationStore

PASSWORD = "correct horse"
OLD_SCHEMA = """
CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE exchanges (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    question TEXT NOT NULL, response TEXT NOT NULL, created_at TEXT NOT NULL
);
INSERT INTO conversations VALUES ('old', 'From before', '2026-12-01');
INSERT INTO exchanges VALUES (1, 'old', 'From before?', '{"answer": "yes"}', '2026-12-01');
"""


class FakePipeline:
    """Answers with the conversation it was given, to show what it remembers."""

    def __init__(self, **kwargs):
        self.generator = SimpleNamespace(provider="stub", model_name="m", _client=None)

    def query(self, question, conversation_history=None, **kwargs):
        remembered = " ".join(turn["content"] for turn in conversation_history or [])
        return {"success": True, "question": question, "answer": f"[{remembered}]", "results": [],
                "sources": [], "provider": "groq", "model": "m", "tokens_used": 1, "error": None}

    def get_stats(self):
        return {}

    def list_documents(self):
        return []

    def delete_document(self, document_id):
        return {"success": True, "deleted_count": 1}


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "data" / "chats.db")


@pytest.fixture
def store(path):
    return AccountStore(path)


@pytest.fixture
def make_app(tmp_path, path, monkeypatch):
    """Builds the real app, without its search models."""
    settings = app_module.settings
    monkeypatch.setattr(app_module, "IndexingPipeline", FakePipeline)
    monkeypatch.setattr(app_module, "JEVOrchestrator",
                        lambda pipeline, **kwargs: JEVOrchestrator(pipeline=pipeline, verify=False))
    monkeypatch.setattr(settings, "CONVERSATIONS_DB", path)
    monkeypatch.setattr(settings, "UPLOAD_FOLDER", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "VECTORSTORE_DIR", str(tmp_path / "vectors"))
    monkeypatch.setattr(settings, "CORS_ORIGINS", ["https://friend.example"])

    def make(**changes):
        for name, value in changes.items():
            monkeypatch.setattr(settings, name, value)
        return app_module.create_app()
    return make


@pytest.fixture
def app(make_app):
    return make_app()


def join(app, name, password=PASSWORD):
    """A new browser in which this person has just signed up."""
    client = app.test_client()
    response = client.post("/api/account", json={"name": name, "password": password})
    assert response.status_code == 201, response.get_json()
    return client


def ask(client, question, chat):
    return client.post("/api/chat", json={"question": question, "session_id": chat, "save": True})


class TestNothingWithoutLogin:
    def test_every_address(self, app):
        """Fails for a new address, until someone decides that it may be public."""
        client, public, protected = app.test_client(), set(), 0
        for rule in app.url_map.iter_rules():
            url = re.sub(r"<int:\w+>", "1", rule.rule)
            url = re.sub(r"<[\w:]+>", "x", url)
            for method in rule.methods - {"OPTIONS", "HEAD"}:
                if client.open(url, method=method, json={}).status_code == 401:
                    protected += 1
                else:
                    public.add(f"{method} {url}")
        assert public == {
            "GET /", "GET /assets/x", "GET /api", "GET /api/health",
            "GET /api/account", "POST /api/account", "POST /api/login", "POST /api/logout",
        }
        assert protected >= 12

    def test_the_public_part_tells_nothing_private(self, app):
        join(app, "Asha")
        stranger = app.test_client()
        assert stranger.get("/api/account").get_json() == {
            "user": None, "questions": None, "first": False, "sign_up": True}
        assert stranger.get("/api/health").status_code == 200
        assert stranger.get("/api/nothing").status_code == 404

    @pytest.mark.parametrize("token", ["", "x", "' OR 1=1 --"])
    def test_a_made_up_login(self, app, token):
        join(app, "Asha")
        client = app.test_client()
        client.set_cookie(COOKIE, token)
        assert client.get("/api/conversations").status_code == 401


class TestSignUpAndLogin:
    def test_first_account_is_the_admin(self, app):
        first, second = join(app, "Asha"), join(app, "Ben")
        assert first.get("/api/account").get_json()["user"] == {"id": 1, "name": "Asha", "admin": True}
        assert second.get("/api/account").get_json()["user"]["admin"] is False

    def test_log_out_and_in(self, app):
        client = join(app, "Asha Rao")
        stolen = client.get_cookie(COOKIE).value
        assert client.get("/api/conversations").status_code == 200
        client.post("/api/logout")
        assert client.get("/api/conversations").status_code == 401
        client.set_cookie(COOKIE, stolen)  # the login itself has ended, not just the cookie
        assert client.get("/api/conversations").status_code == 401
        response = client.post("/api/login", json={"name": " asha  RAO ", "password": PASSWORD})
        assert response.get_json()["user"]["name"] == "Asha Rao"
        assert client.get("/api/conversations").status_code == 200

    @pytest.mark.parametrize("proxy_header", ["", "Fly-Client-IP"])
    def test_the_cookie_is_protected(self, make_app, proxy_header):
        app = make_app(CLIENT_ADDRESS_HEADER=proxy_header)
        body = {"name": "Asha", "password": PASSWORD}
        cookie = app.test_client().post("/api/account", json=body).headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        assert ("Secure" in cookie) == bool(proxy_header)  # a proxy provides HTTPS

    @pytest.mark.parametrize("name, password", [
        ("", PASSWORD), ("A", PASSWORD), ("a" * 41, PASSWORD), ("a\nb<b>", PASSWORD),
        ("ASHA", PASSWORD), ("Ben", "short"), ("Ben", "x" * 201), ("Ben", ""),
        ("Ben", None), (["Ben"], PASSWORD),
    ])
    def test_refused_accounts(self, app, name, password):
        join(app, "Asha")
        client = app.test_client()
        response = client.post("/api/account", json={"name": name, "password": password})
        assert response.status_code == 400 and response.get_json()["error"]
        assert client.get("/api/conversations").status_code == 401

    def test_sign_up_can_be_switched_off(self, make_app):
        app = make_app(ALLOW_SIGN_UP=False)
        assert app.test_client().get("/api/account").get_json()["sign_up"] is True
        join(app, "Asha")  # the first one always can
        client = app.test_client()
        assert client.get("/api/account").get_json()["sign_up"] is False
        response = client.post("/api/account", json={"name": "Ben", "password": PASSWORD})
        assert response.status_code == 400

    def test_wrong_passwords(self, app):
        join(app, "Asha")
        client = app.test_client()

        def log_in(name, password):
            return client.post("/api/login", json={"name": name, "password": password})

        unknown, wrong = log_in("Nobody", PASSWORD), log_in("Asha", "wrong password")
        assert unknown.status_code == wrong.status_code == 403
        assert unknown.get_json() == wrong.get_json()  # doesn't tell who has an account
        for _ in range(4):
            log_in("asha", "wrong password")
        refused = log_in("Asha", PASSWORD)
        assert refused.status_code == 429
        assert "Try again in 5 minutes" in refused.get_json()["error"]
        assert log_in("Nobody", PASSWORD).status_code == 403  # others aren't affected

    @pytest.mark.parametrize("header, other_visitor", [("Fly-Client-IP", 403), ("", 429)])
    def test_behind_a_proxy(self, make_app, header, other_visitor):
        """Someone else's wrong passwords don't keep the owner out, if the proxy is known."""
        app = make_app(CLIENT_ADDRESS_HEADER=header)
        join(app, "Asha")

        def try_from(address):
            return app.test_client().post(
                "/api/login", json={"name": "Asha", "password": "wrong password"},
                headers={"Fly-Client-IP": address}).status_code
        assert [try_from("1.1.1.1") for _ in range(6)] == [403] * 5 + [429]
        assert try_from("2.2.2.2") == other_visitor

    def test_attempts_are_forgotten(self, monkeypatch):
        clock = [0.0]
        monkeypatch.setattr("backend.api.login.time.monotonic", lambda: clock[0])
        attempts = Attempts(most=2, minutes=5)
        attempts.failed("a")
        assert attempts.wait("a") == 0
        attempts.failed("a")
        assert attempts.wait("a") == 5
        clock[0] = 299
        assert attempts.wait("a") == 1
        clock[0] = 301
        assert attempts.wait("a") == 0 and not attempts._wrong

    def test_changing_the_password(self, app):
        client, other_device = join(app, "Asha"), app.test_client()
        other_device.post("/api/login", json={"name": "Asha", "password": PASSWORD})

        def change(old, new):
            return client.put(
                "/api/account/password", json={"password": old, "new_password": new}).status_code

        assert change("wrong password", "a new password") == 403
        assert change(PASSWORD, "short") == 400
        assert other_device.get("/api/conversations").status_code == 200
        assert change(PASSWORD, "a new password") == 200
        assert client.get("/api/conversations").status_code == 200
        assert other_device.get("/api/conversations").status_code == 401
        login = {"name": "Asha", "password": PASSWORD}
        assert other_device.post("/api/login", json=login).status_code == 403


class TestPrivateChats:
    def test_only_the_owner_finds_a_chat(self, app):
        asha, ben = join(app, "Asha"), join(app, "Ben")
        assert ask(asha, "Is my salary 5 lakh?", "chat-a").get_json()["saved"] is True
        assert [c["id"] for c in asha.get("/api/conversations").get_json()["conversations"]] == ["chat-a"]
        assert ben.get("/api/conversations").get_json()["conversations"] == []
        assert ben.get("/api/conversations/chat-a").status_code == 404
        assert ben.delete("/api/conversations/chat-a").status_code == 404
        assert len(asha.get("/api/conversations/chat-a").get_json()["exchanges"]) == 1

    def test_nobody_can_continue_another_persons_chat(self, app):
        asha, ben = join(app, "Asha"), join(app, "Ben")
        ask(asha, "Is my salary 5 lakh?", "chat-a")
        assert "5 lakh" in ask(asha, "And what about tax?", "chat-a").get_json()["answer"]
        theirs = ask(ben, "And what about tax?", "chat-a").get_json()
        assert "lakh" not in theirs["answer"] and theirs["saved"] is False
        assert len(asha.get("/api/conversations/chat-a").get_json()["exchanges"]) == 2

    def test_streamed_answers_are_saved_for_the_right_person(self, app):
        join(app, "Asha")
        ben = join(app, "Ben")
        body = {"question": "How much leave?", "session_id": "chat-b", "save": True, "stream": True}
        assert b'"saved": true' in ben.post("/api/chat", json=body).data
        assert ben.get("/api/conversations/chat-b").status_code == 200

    def test_chats_from_before_the_login_go_to_the_first_account(self, path):
        os.makedirs(os.path.dirname(path))
        db = sqlite3.connect(path)
        db.executescript(OLD_SCHEMA)
        db.close()
        chats, accounts = ConversationStore(path), AccountStore(path)
        first = accounts.create("Asha", PASSWORD)
        second = accounts.create("Ben", PASSWORD)
        assert [c["title"] for c in chats.list(first["id"])] == ["From before"]
        assert chats.get("old", first["id"])["exchanges"][0]["response"] == {"answer": "yes"}
        assert chats.list(second["id"]) == chats.list() == []


class TestAdmin:
    def test_deleting_an_account_deletes_its_chats(self, app, path):
        asha, ben = join(app, "Asha"), join(app, "Ben")
        ask(ben, "SECRET-QUESTION?", "chat-b")
        people = asha.get("/api/people").get_json()["people"]
        assert [p["name"] for p in people] == ["Asha", "Ben"] and "password" not in str(people)
        assert asha.delete("/api/people/2").status_code == 200
        assert asha.delete("/api/people/2").status_code == 404
        assert ben.get("/api/conversations").status_code == 401
        with open(path, "rb") as file:
            assert b"SECRET-QUESTION" not in file.read()
        # A new person must not take over anything from the number of a deleted one
        assert join(app, "Ben").get("/api/account").get_json()["user"]["id"] == 3

    def test_only_the_admin(self, app):
        asha, ben = join(app, "Asha"), join(app, "Ben")
        assert ben.get("/api/people").status_code == 403
        assert ben.delete("/api/people/1").status_code == 403
        assert asha.delete("/api/people/1").status_code == 400  # not themselves


class TestOtherWebsites:
    def test_cannot_use_the_login(self, app):
        client = join(app, "Asha")

        def delete(**headers):
            return client.delete("/api/documents/x", headers={
                key.replace("_", "-"): value for key, value in headers.items()}).status_code

        evil = "http://localhost:8000"
        assert delete(Sec_Fetch_Site="cross-site", Origin="https://evil.example") == 403
        assert delete(Sec_Fetch_Site="same-site", Origin=evil) == 403
        assert delete(Sec_Fetch_Site="cross-site") == 403
        assert delete(Sec_Fetch_Site="same-origin") == 200
        assert delete(Sec_Fetch_Site="cross-site", Origin="https://friend.example") == 200
        assert delete() == 200  # not a browser

    def test_only_listed_ones_may_read(self, app):
        client = join(app, "Asha")
        allowed = client.get("/api/account", headers={"Origin": "https://friend.example"})
        assert allowed.headers["Access-Control-Allow-Origin"] == "https://friend.example"
        assert allowed.headers["Access-Control-Allow-Credentials"] == "true"
        other = client.get("/api/account", headers={"Origin": "https://evil.example"})
        assert "Access-Control-Allow-Origin" not in other.headers

    @pytest.mark.parametrize("origins", [[], ["*"]])
    def test_never_every_website_with_a_login(self, make_app, origins):
        client = make_app(CORS_ORIGINS=origins).test_client()
        headers = client.get("/api/health", headers={"Origin": "https://evil.example"}).headers
        # Without this one, browsers send no login and show no answer to it
        assert "Access-Control-Allow-Credentials" not in headers
        assert ("Access-Control-Allow-Origin" in headers) == bool(origins)

    def test_answers_are_not_kept_by_the_browser(self, app):
        assert join(app, "Asha").get("/api/conversations").headers["Cache-Control"] == "no-store"


class TestStore:
    def test_the_file_has_no_passwords_or_logins(self, store, path):
        user = store.create("Asha", PASSWORD)
        token = store.log_in(user["id"])
        assert store.user_of(token) == user
        with open(path, "rb") as file:
            content = file.read()
        assert PASSWORD.encode() not in content and token.encode() not in content

    def test_logins_end(self, store, monkeypatch):
        token = store.log_in(store.create("Asha", PASSWORD)["id"])
        now = accounts_module.time.time()
        monkeypatch.setattr(accounts_module.time, "time", lambda: now + 29 * 86400)
        assert store.user_of(token)
        monkeypatch.setattr(accounts_module.time, "time", lambda: now + 31 * 86400)
        assert store.user_of(token) is None

    def test_forgotten_password(self, store, path, monkeypatch, capsys):
        token = store.log_in(store.create("Asha", PASSWORD)["id"])
        monkeypatch.setattr("backend.config.settings.CONVERSATIONS_DB", path)
        typed = iter(["a new password", "another one", "short", "short"] + ["a new password"] * 2)
        monkeypatch.setattr(accounts_module, "getpass", lambda prompt: next(typed))
        with pytest.raises(SystemExit, match="Accounts: Asha"):
            main(["Ben"])
        for problem in ("different", "at least 10"):
            with pytest.raises(SystemExit, match=problem):
                main(["asha"])
        assert store.check("Asha", PASSWORD)
        main(["asha"])
        assert "can log in" in capsys.readouterr().out
        assert store.check("Asha", "a new password") and not store.check("Asha", PASSWORD)
        assert store.user_of(token) is None

    def test_same_name_at_the_same_time(self, store):
        from concurrent.futures import ThreadPoolExecutor

        def create(number):
            try:
                return store.create("Asha", PASSWORD)
            except AccountError:
                return None
        with ThreadPoolExecutor(4) as pool:
            made = [user for user in pool.map(create, range(4)) if user]
        assert len(made) == 1 and made[0]["admin"]
