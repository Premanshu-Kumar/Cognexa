"""
Web Server Tests
=================
Checks that browser connections stay open. A browser that has to open a new one
for every request can lose some of them, which leaves the page blank.

Run:
    pytest tests/test_server.py -v
"""

from __future__ import annotations

import http.client
import os
import sys
import threading

import pytest
from flask import Flask, Response, request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend import server
from backend.api.routes import api_bp

MB = 1024 * 1024


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MB
    app.register_blueprint(api_bp)
    app.release = threading.Event()
    app.waiting = threading.Semaphore(0)

    @app.route("/quick")
    def quick():
        return "quick"

    @app.route("/slow")
    def slow():
        app.waiting.release()
        app.release.wait(20)
        return "slow"

    @app.route("/pieces")
    def pieces():
        def write():
            yield "first\n"
            app.release.wait(20)
            yield "second\n"
        return Response(write(), mimetype="application/x-ndjson")

    @app.route("/receive", methods=["POST"])
    def receive():
        return str(len(request.get_data()))

    return app


@pytest.fixture
def connect(app):
    """Run the real server and return a function that connects to it."""
    running = server.create_server(app, "127.0.0.1", 0)
    # One address where IPv6 is missing, otherwise two
    addresses = getattr(running, "effective_listen", None) or [
        (running.effective_host, running.effective_port)
    ]

    def serve():
        try:
            running.run()
        except OSError:
            pass  # closed below, while it was listening

    threading.Thread(target=serve, daemon=True).start()
    connections = []

    def _connect(address=0):
        connections.append(http.client.HTTPConnection(*addresses[address], timeout=20))
        return connections[-1]

    _connect.addresses = addresses
    yield _connect
    app.release.set()
    for connection in connections:
        connection.close()
    running.close()


def ask(connection, path, **kwargs):
    connection.request(kwargs.pop("method", "GET"), path, **kwargs)
    response = connection.getresponse()
    return response, response.read()


def test_requests_share_one_connection(connect):
    connection = connect()
    connection.connect()
    first_socket = connection.sock
    for path, status in [("/quick", 200), ("/missing", 404), ("/quick", 200)]:
        response, _ = ask(connection, path)
        assert response.status == status
        assert (response.getheader("Connection") or "").lower() != "close"
        # http.client drops its socket when the server ends the connection
        assert connection.sock is first_socket


def test_answers_at_every_address_of_localhost(connect):
    hosts = [host for host, _ in connect.addresses]
    assert hosts in (["127.0.0.1", "::1"], ["127.0.0.1"])  # never beyond this computer
    for address in range(len(hosts)):
        assert ask(connect(address), "/quick")[1] == b"quick"


def test_starts_without_ipv6_and_reports_a_taken_port(app, monkeypatch):
    listen = server._listen

    def no_ipv6(app, addresses):
        if "::1" in addresses:
            raise OSError("IPv6 is not available")
        return listen(app, addresses)

    monkeypatch.setattr(server, "_listen", no_ipv6)
    running = server.create_server(app, "127.0.0.1", 0)
    assert running.effective_host == "127.0.0.1"
    running.close()

    def taken(app, addresses):
        raise OSError("port is taken")

    monkeypatch.setattr(server, "_listen", taken)
    with pytest.raises(OSError, match="taken"):
        server.create_server(app, "127.0.0.1", 5000)


def test_page_stays_usable_while_answers_are_written(app, connect):
    for _ in range(server.THREADS - 1):
        connect().request("GET", "/slow")
    for _ in range(server.THREADS - 1):
        assert app.waiting.acquire(timeout=10)
    assert ask(connect(), "/quick")[1] == b"quick"


def test_text_is_sent_as_soon_as_it_is_written(app, connect):
    connection = connect()
    connection.request("GET", "/pieces")
    response = connection.getresponse()
    assert response.readline() == b"first\n"  # the rest isn't written yet
    app.release.set()
    assert response.read() == b"second\n"


def test_file_that_is_too_large_gets_the_apps_own_message(connect):
    assert ask(connect(), "/receive", method="POST", body=b"x" * MB)[1] == str(MB).encode()
    response, body = ask(connect(), "/receive", method="POST", body=b"x" * (2 * MB))
    assert response.status == 413
    assert b"File is too large (max 1 MB)" in body


def test_only_debug_mode_uses_flasks_own_server(app, monkeypatch):
    used = []
    monkeypatch.setattr(app, "run", lambda **options: used.append(options))
    monkeypatch.setattr(
        server, "create_server",
        lambda *address: type("Fake", (), {"run": lambda self: used.append(address)})(),
    )
    server.run(app, "127.0.0.1", 5000)
    assert used == [(app, "127.0.0.1", 5000)]
    server.run(app, "127.0.0.1", 5000, debug=True)
    assert used[1:] == [{"host": "127.0.0.1", "port": 5000, "debug": True}]
