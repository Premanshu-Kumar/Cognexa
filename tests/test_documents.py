"""
Phase 1 — Document Handling Tests
==================================
Covers extraction (PDF pages, Word tables, encodings, bad files), duplicate
and replacement handling, and the upload / list / delete endpoints.

Uses a real ChromaDB store but a fake embedding model, so it runs fast.

Run:
    pytest tests/test_documents.py -v
"""

from __future__ import annotations

import io
import os
import re
import sys

import numpy as np
import pytest
from docx import Document
from flask import Flask

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.orchestrator import JEVOrchestrator
from backend.api.routes import api_bp
from backend.rag import embeddings
from backend.rag.ingestion import DocumentIngestor
from backend.rag.pipeline import IndexingPipeline


class FakeModel:
    """Bag-of-words vectors: texts that share words are similar."""

    def __init__(self, name):
        pass

    def get_embedding_dimension(self):
        return 256

    def encode(self, texts, **kwargs):
        vectors = np.full((len(texts), 256), 1e-3)
        for row, text in zip(vectors, texts):
            for word in re.findall(r"\w+", text.lower()):
                row[sum(ord(c) * 31 ** i for i, c in enumerate(word)) % 256] += 1
        return vectors


def make_pdf(*pages: str) -> bytes:
    """Build a minimal PDF with one line of text per page."""
    count = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    body, offsets = "%PDF-1.4\n", []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{obj}\nendobj\n"
    xref = len(body)
    body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    body += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    body += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
    body += f"startxref\n{xref}\n%%EOF\n"
    return body.encode("latin-1")


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
    return IndexingPipeline(
        chunk_size=200,
        chunk_overlap=20,
        persist_directory=str(tmp_path / "store"),
        llm_provider="stub",
    )


@pytest.fixture
def uploads(tmp_path):
    return tmp_path / "uploads"


@pytest.fixture
def client(pipeline, uploads):
    app = Flask(__name__)
    app.config.update(
        PIPELINE=pipeline,
        ORCHESTRATOR=JEVOrchestrator(pipeline=pipeline),
        UPLOAD_FOLDER=str(uploads),
        MAX_CONTENT_LENGTH=1024 * 1024,
    )
    app.register_blueprint(api_bp)
    return app.test_client()


def upload(client, name, content):
    return client.post("/api/upload", data={"file": (io.BytesIO(content), name)})


# ═══════════════════════════════════════════════════════════
# Extraction
# ═══════════════════════════════════════════════════════════

class TestExtraction:
    @staticmethod
    def _extract(tmp_path, name, content):
        path = tmp_path / name
        path.write_bytes(content)
        return DocumentIngestor().extract_text(str(path))

    def test_pdf_pages_are_numbered(self, tmp_path):
        result = self._extract(tmp_path, "a.pdf", make_pdf("First", "", "Third"))
        assert [(p["page"], p["text"].strip()) for p in result["pages"]] == [
            (1, "First"), (3, "Third"),
        ]

    def test_docx_includes_tables_in_order(self, tmp_path):
        doc = Document()
        doc.add_paragraph("Before")
        table = doc.add_table(rows=2, cols=2)
        for cell, text in zip(table._cells, ["Leave", "Days", "Annual", "20"]):
            cell.text = text
        doc.add_paragraph("After")
        buffer = io.BytesIO()
        doc.save(buffer)

        result = self._extract(tmp_path, "a.docx", buffer.getvalue())
        assert result["text"] == "Before\n\nLeave | Days\nAnnual | 20\n\nAfter"

    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
    def test_txt_encodings(self, tmp_path, encoding):
        result = self._extract(tmp_path, "a.txt", "Café – 20 €".encode(encoding))
        assert result["text"] == "Café – 20 €"

    @pytest.mark.parametrize("name, content, message", [
        ("a.pdf", b"just text", "not a valid PDF"),
        ("a.pdf", b"%PDF-1.4 broken", "corrupted"),
        ("a.pdf", make_pdf(""), "OCR"),
        ("a.docx", b"just text", "not a valid DOCX"),
        ("a.txt", b"\x89PNG\x00\x01", "not a plain-text"),
        ("a.txt", b"  \n ", "no extractable text"),
    ])
    def test_bad_files_are_explained(self, tmp_path, name, content, message):
        result = self._extract(tmp_path, name, content)
        assert result["success"] is False
        assert message in result["error"]


# ═══════════════════════════════════════════════════════════
# Upload, list, delete
# ═══════════════════════════════════════════════════════════

class TestDocumentLifecycle:
    def test_same_content_is_indexed_once(self, client, uploads):
        first = upload(client, "policy.txt", b"Annual leave is 20 days")
        again = upload(client, "copy.txt", b"Annual leave is 20 days")

        assert (first.status_code, again.status_code) == (201, 200)
        assert again.get_json()["duplicate"] is True
        assert again.get_json()["document_id"] == first.get_json()["document_id"]
        assert client.get("/api/documents").get_json()["total_chunks"] == 1
        assert len(os.listdir(uploads)) == 1

    def test_changed_file_replaces_old_version(self, client, uploads):
        old = upload(client, "policy.txt", b"Annual leave is 20 days").get_json()
        new = upload(client, "policy.txt", b"Annual leave is 25 days").get_json()

        assert new["replaced_documents"] == [old["document_id"]]
        hits = client.post("/api/search", json={"query": "annual leave"}).get_json()
        assert [h["text"] for h in hits["results"]] == ["Annual leave is 25 days"]
        assert os.listdir(uploads) == [f"{new['document_id']}.txt"]

    def test_failed_update_keeps_old_version(self, client, uploads):
        old = upload(client, "a.pdf", make_pdf("Annual leave")).get_json()
        assert upload(client, "a.pdf", b"broken").status_code == 422

        docs = client.get("/api/documents").get_json()["documents"]
        assert [d["document_id"] for d in docs] == [old["document_id"]]
        assert os.listdir(uploads) == [f"{old['document_id']}.pdf"]

    def test_list_documents(self, client):
        upload(client, "a.txt", b"word " * 100)
        upload(client, "b.txt", b"Other text")
        data = client.get("/api/documents").get_json()

        assert data["total_documents"] == 2
        assert {d["source"] for d in data["documents"]} == {"a.txt", "b.txt"}
        assert sum(d["chunks"] for d in data["documents"]) == data["total_chunks"] > 2
        assert "persist_directory" not in data

    def test_delete_document(self, client, uploads):
        doc_id = upload(client, "a.txt", b"Annual leave").get_json()["document_id"]
        upload(client, "b.txt", b"Sick leave")

        assert client.delete(f"/api/documents/{doc_id}").status_code == 200
        assert client.delete(f"/api/documents/{doc_id}").status_code == 404
        docs = client.get("/api/documents").get_json()["documents"]
        assert [d["source"] for d in docs] == ["b.txt"]
        assert len(os.listdir(uploads)) == 1

    def test_large_document_is_added_in_batches(self, pipeline, tmp_path, monkeypatch):
        manager = pipeline.embedding_manager
        monkeypatch.setattr(manager.client, "get_max_batch_size", lambda: 2)
        path = tmp_path / "big.txt"
        path.write_text("word " * 300)

        result = pipeline.process_document(str(path))
        assert result["chunks_indexed"] == manager.collection.count() > 4
        assert manager.delete_document(result["document_id"])["success"]
        assert manager.collection.count() == 0

    def test_failed_indexing_leaves_nothing_behind(self, pipeline, monkeypatch):
        manager = pipeline.embedding_manager
        monkeypatch.setattr(manager.client, "get_max_batch_size", lambda: 1)
        chunks = [
            {"text": "ok", "metadata": {"source": "a"}},
            {"text": "bad", "metadata": {"source": "a"}},
        ]
        real_add, calls = manager.collection.add, []

        def failing_add(**kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("disk full")
            real_add(**kwargs)

        monkeypatch.setattr(manager.collection, "add", failing_add)
        with pytest.raises(RuntimeError):
            manager.add_documents(chunks, "doc")
        assert manager.collection.count() == 0


# ═══════════════════════════════════════════════════════════
# API behaviour
# ═══════════════════════════════════════════════════════════

class TestAPI:
    def test_chat_cites_document_and_page(self, client):
        upload(client, "book.pdf", make_pdf("Salary and bonus", "Annual leave days"))
        data = client.post(
            "/api/chat", json={"question": "What are annual leave days?", "top_k": 1}
        ).get_json()

        assert data["sources"] == ["book.pdf"]
        [citation] = data["citations"]
        assert (citation["source"], citation["page"]) == ("book.pdf", 2)
        assert "Annual leave" in citation["snippet"]
        assert "[Source: book.pdf, page 2]" in data["answer"]

    def test_unicode_and_path_filenames(self, client, uploads):
        name = upload(client, "../../छुट्टी नीति.txt", b"Leave").get_json()["source"]
        assert name == "छुट्टी नीति.txt"
        assert len(os.listdir(uploads)) == 1

    def test_too_large_file_returns_json(self, client):
        resp = upload(client, "a.txt", b"x" * (1024 * 1024 + 1))
        assert resp.status_code == 413
        assert "max 1 MB" in resp.get_json()["error"]

    def test_unknown_route_returns_json(self, client):
        resp = client.get("/api/nope")
        assert resp.status_code == 404
        assert "error" in resp.get_json()

    @pytest.mark.parametrize("path", ["/api/search", "/api/chat"])
    @pytest.mark.parametrize("body", [[1], {"query": 5}, "text"])
    def test_malformed_json_is_rejected(self, client, path, body):
        assert client.post(path, json=body).status_code == 400
