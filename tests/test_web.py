"""
Web Page Tests
===============
Checks how Flask serves the page. The page's own logic is tested in
frontend/src/logic.test.js (npm test).

Run:
    pytest tests/test_web.py -v
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
from flask import Flask

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.api.routes import api_bp
from backend.web import register_frontend


@pytest.fixture
def client(tmp_path):
    app = Flask(__name__)
    app.register_blueprint(api_bp)
    register_frontend(app, str(tmp_path / "dist"), {"name": "Test API"})
    return app.test_client()


@pytest.fixture
def built(tmp_path):
    (tmp_path / "dist" / "assets").mkdir(parents=True)
    (tmp_path / "dist" / "index.html").write_text("<title>Cognexa</title>")
    (tmp_path / "dist" / "assets" / "app.js").write_text("1")
    (tmp_path / "secret.txt").write_text("secret")


def test_explains_how_to_build_the_page(client):
    body = client.get("/").get_json()
    assert body["name"] == "Test API"
    assert "npm run build" in body["page"]
    assert client.get("/assets/app.js").status_code == 404


def test_serves_the_built_page(client, built):
    response = client.get("/")
    assert response.mimetype == "text/html"
    assert b"Cognexa" in response.data
    assert "javascript" in client.get("/assets/app.js").mimetype
    assert client.get("/api").get_json() == {"name": "Test API"}


@pytest.mark.parametrize("path", [
    "/assets/../../secret.txt", "/assets/..%2f..%2fsecret.txt", "/assets/..%5c..%5csecret.txt",
])
def test_serves_nothing_outside_the_page(client, built, path):
    response = client.get(path)
    assert response.status_code == 404
    assert b"secret" not in response.data


def test_health_names_the_llm(client):
    assert client.get("/api/health").get_json()["llm"] == {"provider": None, "model": None}
    client.application.config["PIPELINE"] = SimpleNamespace(
        generator=SimpleNamespace(provider="groq", model_name="m", groq_api_key="key")
    )
    response = client.get("/api/health")
    assert response.get_json()["llm"] == {"provider": "groq", "model": "m"}
    assert b"key" not in response.data
