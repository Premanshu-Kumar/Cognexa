"""
API Routes
==========
Flask blueprint exposing REST endpoints for the RAG application.

Endpoints:
    POST /api/upload      — Upload and index a document
    GET  /api/documents   — List indexed documents, with stats
    DELETE /api/documents/<id> — Remove a document
    POST /api/search      — Semantic search over indexed chunks
    POST /api/chat        — Full RAG chat (via JEV orchestrator or direct RAG)
    GET  /api/conversations — List saved conversations
    GET  /api/conversations/<id> — Open a saved conversation
    DELETE /api/conversations/<id> — Delete a saved conversation
    GET  /api/health      — Health check
    GET  /api/jev/status  — JEV orchestrator status (Phase 3)

All but the health check need a login: see login.py.
"""

from __future__ import annotations

import glob
import os
import logging
import queue
import re
import threading
import uuid
from typing import Any, Dict, List, Optional

from flask import Blueprint, Response, request, jsonify, current_app, g
from werkzeug.exceptions import HTTPException

from backend.conversations import VALID_ID
from backend.limits import LimitReached
from backend.rag.generation import OnEvent

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _allowed_file(filename: str) -> bool:
    """Check whether the file extension is in the allowed set."""
    allowed = current_app.config.get("ALLOWED_EXTENSIONS", {"pdf", "txt", "docx"})
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


def _display_name(filename: str) -> str:
    """Reduce an uploaded filename to a safe name for citations."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[\x00-\x1f\x7f\s]+", " ", name).strip()
    stem, ext = os.path.splitext(name)
    return stem[:150] + ext


def _remove_upload(document_id: str) -> None:
    """Delete the stored file of a document that is no longer indexed."""
    folder = glob.escape(current_app.config["UPLOAD_FOLDER"])
    for path in glob.glob(os.path.join(folder, f"{glob.escape(document_id)}.*")):
        try:
            os.remove(path)
        except OSError:
            logger.warning("Could not remove stored file: %s", path)


def _owner() -> Optional[int]:
    """The account that is logged in. Chats are only found together with it."""
    user = g.get("user")
    return user["id"] if user else None


def _memory_key(owner: Optional[int], session_id: str) -> str:
    """Name of a chat in JEV's memory, so that nobody can continue another person's."""
    return f"{owner}:{session_id}"


_SCORES = ("similarity", "keyword_score", "rerank_score")


def _save_exchange(
    conversation_id: str,
    response: Dict[str, Any],
    results: List[Dict[str, Any]],
    owner: Optional[int],
) -> bool:
    """
    Save an answer to its conversation. Failed answers are not saved, and a
    problem with saving never costs the user the answer.
    """
    store = current_app.config.get("CONVERSATIONS")
    if store is None or response.get("warning"):
        return False
    try:
        store.add_exchange(conversation_id, response["question"], {
            "answer": response["answer"],
            "provider": response["provider"],
            "model": response["model"],
            "tokens_used": response["tokens_used"],
            "jev": response["jev"],
            "results": [
                {
                    "text": hit.get("text", ""),
                    **{key: hit[key] for key in _SCORES if key in hit},
                    "metadata": {
                        key: hit.get("metadata", {}).get(key)
                        for key in ("source", "page", "document_id")
                    },
                }
                for hit in results
            ],
        }, owner)
        return True
    except Exception:
        logger.exception("Could not save the conversation")
        return False


def json_body() -> Dict[str, Any]:
    """Return the JSON object in the request, or {} if there is none."""
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _citations(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Turn retrieved chunks into citations: one per document page, keeping
    the best-matching chunk (results are sorted best first).
    """
    citations: Dict[Any, Dict[str, Any]] = {}
    for hit in results:
        meta = hit.get("metadata", {})
        key = (meta.get("document_id") or meta.get("source"), meta.get("page"))
        if key not in citations:
            text = hit.get("text", "")
            citations[key] = {
                "source": meta.get("source"),
                "page": meta.get("page"),
                "document_id": meta.get("document_id"),
                "similarity": hit.get("similarity"),
                "snippet": text[:200] + ("…" if len(text) > 200 else ""),
            }
    return list(citations.values())


@api_bp.app_errorhandler(HTTPException)
def http_error(exc: HTTPException):
    """Return errors such as 404 and 413 as JSON instead of HTML."""
    message = exc.description
    if exc.code == 413:
        limit = current_app.config.get("MAX_CONTENT_LENGTH")
        message = "File is too large"
        if limit:
            message += f" (max {limit // (1024 * 1024)} MB)"
    return jsonify({"error": message}), exc.code


# ── Health ───────────────────────────────────────────────────

@api_bp.route("/health", methods=["GET"])
def health():
    """Simple liveness probe."""
    jev_enabled = current_app.config.get("JEV_ENABLED", False)
    generator = getattr(current_app.config.get("PIPELINE"), "generator", None)
    return jsonify({
        "status": "ok",
        "message": "RAG Chatbot API is running",
        "jev_enabled": jev_enabled,
        # Tells users where their questions go; "stub" means no AI key is set
        "llm": {
            "provider": getattr(generator, "provider", None),
            "model": getattr(generator, "model_name", None),
        },
    }), 200


# ── Document Upload ──────────────────────────────────────────

@api_bp.route("/upload", methods=["POST"])
def upload_document():
    """
    Upload a document to be indexed into the knowledge base.

    Expects a multipart/form-data request with a ``file`` field.

    Returns:
        201 on success with indexing summary. A changed file with the name
            of an indexed one replaces it.
        200 if the same content is already indexed.
        400 on validation error, 413 if the file is too large.
        422 if the file can't be read (corrupted, password-protected, no text).
        500 on processing error.
    """
    # Validate file presence
    if "file" not in request.files:
        return jsonify({"error": "No file provided. Use the 'file' form field."}), 400

    file = request.files["file"]

    if file.filename == "" or file.filename is None:
        return jsonify({"error": "No file selected"}), 400

    if not _allowed_file(file.filename):
        allowed = current_app.config.get("ALLOWED_EXTENSIONS", {"pdf", "txt", "docx"})
        return jsonify({
            "error": f"Unsupported file type. Allowed: {', '.join(sorted(allowed))}"
        }), 400

    # Store under a generated name, so uploads can't overwrite each other
    filename = _display_name(file.filename)
    ext = os.path.splitext(filename)[1].lower()
    upload_dir = current_app.config["UPLOAD_FOLDER"]
    os.makedirs(upload_dir, exist_ok=True)
    temp_path = os.path.join(upload_dir, f"tmp-{uuid.uuid4().hex}{ext}")

    # Process through indexing pipeline
    try:
        file.save(temp_path)
        pipeline = current_app.config["PIPELINE"]
        result = pipeline.process_document(temp_path, source_name=filename)

        if not result.get("success"):
            return jsonify({
                "error": f"Processing failed at stage: {result.get('stage', 'unknown')}",
                "details": result.get("error"),
            }), 422

        document_id = result["document_id"]
        duplicate = result.get("duplicate", False)
        replaced = result.get("replaced_documents", [])

        if duplicate:
            message = f"'{filename}' is already indexed as '{result['source']}'"
        else:
            os.replace(temp_path, os.path.join(upload_dir, f"{document_id}{ext}"))
            for old_id in replaced:
                _remove_upload(old_id)
            message = f"Document '{filename}' uploaded and indexed successfully"

        return jsonify({
            "message": message,
            "duplicate": duplicate,
            "replaced_documents": replaced,
            "document_id": document_id,
            "source": result.get("source"),
            "file_type": result.get("file_type"),
            "text_length": result.get("text_length"),
            "chunks_created": result.get("chunks_created"),
            "chunks_indexed": result.get("chunks_indexed"),
            "total_in_store": result.get("total_in_store"),
        }), 200 if duplicate else 201

    except Exception:
        logger.exception("Upload processing error")
        return jsonify({"error": "Internal processing error"}), 500

    finally:
        # Still there only if the file was rejected or a duplicate
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ── Search ───────────────────────────────────────────────────

@api_bp.route("/search", methods=["POST"])
def search():
    """
    Semantic search over the indexed knowledge base.

    Expects JSON body::

        { "query": "...", "top_k": 5 }

    Returns:
        200 with matched chunks, context, and sources.
    """
    data = json_body()
    query = data.get("query")

    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "Missing 'query' in request body"}), 400
    query = query.strip()

    top_k = data.get("top_k", current_app.config.get("TOP_K", 5))
    try:
        top_k = int(top_k)
        if top_k < 1 or top_k > 50:
            return jsonify({"error": "top_k must be between 1 and 50"}), 400
    except (TypeError, ValueError):
        return jsonify({"error": "top_k must be an integer"}), 400

    try:
        pipeline = current_app.config["PIPELINE"]
        results = pipeline.embedding_manager.search(query, top_k=top_k)

        # Build response
        sources = set()
        for r in results:
            src = r.get("metadata", {}).get("source")
            if src:
                sources.add(src)

        return jsonify({
            "query": query,
            "results": results,
            "sources": sorted(sources),
            "result_count": len(results),
        }), 200

    except Exception:
        logger.exception("Search error")
        return jsonify({"error": "Search failed"}), 500


# ── Chat (Phase 3 — JEV Orchestration) ──────────────────────

@api_bp.route("/chat", methods=["POST"])
def chat():
    """
    Full RAG chat endpoint — routes through the JEV orchestrator when
    enabled, or falls back to direct RAG pipeline.

    Expects JSON body::

        {
          "question": "How many annual leave days are employees entitled to?",
          "top_k": 5,                    # optional
          "min_similarity": 0.25,        # optional
          "session_id": "...",           # optional, continues a chat; send
                                         # back the one from the last response
          "save": true,                  # optional, keeps the exchange under
                                         # /api/conversations/<session_id>
          "stream": true,                # optional, sends the answer while it
                                         # is written (see below)
          "history": [                  # optional multi-turn context
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
          ]
        }

    Returns:
        200 with answer, sources, citations (document and page), model metadata,
        session_id and JEV orchestration metadata (when JEV is enabled).
        400 on validation error.
        429 if this person can't ask more questions for now.
        500 on internal error.

        With "stream", 200 and one JSON object per line instead::

            {"type": "status", "status": "writing"}     # a draft starts
            {"type": "text", "text": "Employees get "}  # its next piece
            {"type": "status", "status": "checking"}    # it is being verified
            {"type": "status", "status": "rewriting"}   # it failed: drop it
            {"type": "done", "response": {...}}         # as without "stream"
            {"type": "error", "error": "Chat failed"}   # instead of "done"

        Drafts are unverified. Only the answer in "done" counts.
    """
    data = json_body()

    # Accept both "question" and "query" for convenience
    question = data.get("question") or data.get("query") or ""
    question = question.strip() if isinstance(question, str) else ""
    if not question:
        return jsonify({
            "error": "Missing 'question' (or 'query') in request body"
        }), 400

    if len(question) > 4000:
        return jsonify({"error": "Question is too long (max 4000 characters)"}), 400

    # Optional parameters with validation
    top_k = data.get("top_k", current_app.config.get("TOP_K", 5))
    try:
        top_k = int(top_k)
        if top_k < 1 or top_k > 50:
            return jsonify({"error": "top_k must be between 1 and 50"}), 400
    except (TypeError, ValueError):
        return jsonify({"error": "top_k must be an integer"}), 400

    min_similarity = data.get(
        "min_similarity",
        current_app.config.get("MIN_SIMILARITY", 0.0),
    )
    try:
        min_similarity = float(min_similarity)
        if not 0.0 <= min_similarity <= 1.0:
            return jsonify({"error": "min_similarity must be between 0.0 and 1.0"}), 400
    except (TypeError, ValueError):
        return jsonify({"error": "min_similarity must be a number"}), 400

    # Optional session; a new unguessable ID starts a new conversation
    session_id = data.get("session_id")
    if session_id is None:
        session_id = uuid.uuid4().hex
    elif not isinstance(session_id, str) or not 1 <= len(session_id.strip()) <= 128:
        return jsonify({
            "error": "session_id must be a string of 1 to 128 characters"
        }), 400
    else:
        session_id = session_id.strip()

    save = data.get("save") is True
    if save and not VALID_ID.fullmatch(session_id):
        return jsonify({
            "error": "To save a chat, session_id may only contain letters, digits, - and _"
        }), 400

    # Optional conversation history
    history: List[Dict[str, str]] = data.get("history") or data.get("conversation_history") or []
    if history and not isinstance(history, list):
        return jsonify({"error": "'history' must be a list of message objects"}), 400

    # Sanitize history entries
    clean_history: List[Dict[str, str]] = []
    for turn in history[-8:]:  # keep last 8 turns max
        if isinstance(turn, dict):
            role = turn.get("role", "")
            content = turn.get("content", "")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                clean_history.append({"role": role, "content": content.strip()[:2000]})

    options = {
        "question": question,
        "top_k": top_k,
        "min_similarity": min_similarity,
        "history": clean_history or None,
        "session_id": session_id,
        "include_chunks": bool(data.get("include_chunks", False)),
        "save": save,
        "owner": _owner(),
    }
    limits = current_app.config.get("LIMITS")
    try:
        options["taken"] = limits.take(g.user) if limits else None
        if data.get("stream") is True:
            return _stream_answer(options)
        return jsonify(_answer(**options)), 200
    except LimitReached as reached:
        return jsonify({"error": str(reached)}), 429
    except Exception:
        logger.exception("Chat error")
        return jsonify({"error": "Chat failed"}), 500


def _used_ai(response: Dict[str, Any]) -> bool:
    """Whether an answer cost a request. Small talk, for example, doesn't."""
    if (response["jev"] or {}).get("intent_method") == "llm":
        return True
    return (
        response["provider"] not in (None, "system", "stub")
        and response["result_count"] > 0
        and "warning" not in response
    )


def _answer(taken: Optional[int], **options: Any) -> Dict[str, Any]:
    """
    Answer a question and return the body of the response. ``taken`` is given
    back to the person's limit if the AI wasn't used or had a problem.
    """
    counts = False
    try:
        response = _respond(**options)
        counts = _used_ai(response)
        return response
    finally:
        if taken is not None and not counts:
            current_app.config["LIMITS"].give_back(taken)


def _respond(
    *,
    question: str,
    top_k: int,
    min_similarity: float,
    history: Optional[List[Dict[str, str]]],
    session_id: str,
    include_chunks: bool,
    save: bool,
    owner: Optional[int],
    on_event: Optional[OnEvent] = None,
) -> Dict[str, Any]:
    settings = {
        "question": question,
        "top_k": top_k,
        "min_similarity": min_similarity,
        "conversation_history": history,
        "on_event": on_event,
    }
    orchestrator = current_app.config.get("ORCHESTRATOR")
    if orchestrator is not None:
        result = orchestrator.orchestrate(
            **settings, session_id=_memory_key(owner, session_id)
        )
    else:
        # JEV disabled: plain RAG. Sessions need JEV, unless the chat is saved.
        result = current_app.config["PIPELINE"].query(**settings)

    results = result.get("results", [])
    response: Dict[str, Any] = {
        "question": question,
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "citations": _citations(results),
        "result_count": result.get("result_count", 0),
        "model": result.get("model"),
        "provider": result.get("provider"),
        "tokens_used": result.get("tokens_used"),
        "session_id": session_id if orchestrator is not None or save else None,
        "jev": result.get("jev"),
    }
    if include_chunks:
        response["results"] = results
    if result.get("error"):
        response["warning"] = result["error"]
    if save:
        response["saved"] = _save_exchange(session_id, response, results, owner)
    return response


def _stream_answer(options: Dict[str, Any]) -> Response:
    """
    Answer a question while telling the client what happens, one JSON object
    per line. The last line is {"type": "done", "response": ...} with the same
    body as without streaming, or {"type": "error", "error": "..."}.
    """
    app = current_app._get_current_object()
    events: queue.SimpleQueue = queue.SimpleQueue()

    def work() -> None:
        try:
            with app.app_context():
                response = _answer(**options, on_event=events.put)
            events.put({"type": "done", "response": response})
        except Exception:
            logger.exception("Chat error")
            events.put({"type": "error", "error": "Chat failed"})
        events.put(None)

    # In a thread of its own, the answer is finished and saved even if the
    # client has gone away
    threading.Thread(target=work, name="answer", daemon=True).start()
    return Response(
        (app.json.dumps(event) + "\n" for event in iter(events.get, None)),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


# ── Document management ──────────────────────────────────────

@api_bp.route("/documents", methods=["GET"])
def documents_stats():
    """List indexed documents, with vector store statistics."""
    try:
        pipeline = current_app.config["PIPELINE"]
        stats = pipeline.get_stats()
        stats.pop("persist_directory", None)  # server path, not for clients
        stats["documents"] = pipeline.list_documents()
        return jsonify(stats), 200
    except Exception:
        logger.exception("Stats error")
        return jsonify({"error": "Could not list documents"}), 500


@api_bp.route("/documents/<document_id>", methods=["DELETE"])
def delete_document(document_id: str):
    """
    Remove a document's chunks and stored file.

    Returns:
        200 on success, 404 if there is no such document.
    """
    result = current_app.config["PIPELINE"].delete_document(document_id)
    if not result["success"]:
        return jsonify({"error": "Could not delete the document"}), 500
    if result["deleted_count"] == 0:
        return jsonify({"error": "Document not found"}), 404

    _remove_upload(document_id)
    return jsonify({
        "message": "Document deleted",
        "document_id": document_id,
        "chunks_deleted": result["deleted_count"],
    }), 200


# ── Saved conversations ──────────────────────────────────────

@api_bp.route("/conversations", methods=["GET"])
def list_conversations():
    """List your saved conversations, the most recently used first."""
    conversations = current_app.config["CONVERSATIONS"].list(_owner())
    return jsonify({"conversations": conversations}), 200


@api_bp.route("/conversations/<conversation_id>", methods=["GET"])
def get_conversation(conversation_id: str):
    """Return a saved conversation with its questions and answers."""
    conversation = current_app.config["CONVERSATIONS"].get(conversation_id, _owner())
    if conversation is None:
        return jsonify({"error": "This chat doesn't exist any more."}), 404
    return jsonify(conversation), 200


@api_bp.route("/conversations/<conversation_id>", methods=["DELETE"])
def delete_conversation(conversation_id: str):
    """Delete a saved conversation, and what JEV remembers of it."""
    deleted = current_app.config["CONVERSATIONS"].delete(conversation_id, _owner())
    orchestrator = current_app.config.get("ORCHESTRATOR")
    if orchestrator is not None:
        orchestrator.forget_session(_memory_key(_owner(), conversation_id))
    if not deleted:
        return jsonify({"error": "This chat doesn't exist any more."}), 404
    return jsonify({"message": "Conversation deleted", "id": conversation_id}), 200


# ── JEV Status (Phase 3) ────────────────────────────────────

@api_bp.route("/jev/status", methods=["GET"])
def jev_status():
    """
    Return the JEV orchestrator status, tools, routing table,
    and memory statistics.
    """
    orchestrator = current_app.config.get("ORCHESTRATOR")
    if orchestrator is None:
        return jsonify({
            "jev_enabled": False,
            "message": "JEV orchestrator is not enabled",
        }), 200

    return jsonify({
        "jev_enabled": True,
        **orchestrator.get_status(),
    }), 200
