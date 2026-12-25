"""
Flask Application Entry Point
==============================
Creates the Flask app, registers blueprints, and initializes
the RAG indexing + query pipeline and JEV orchestrator as shared
application-level resources.

Usage:
    python backend/app.py
"""

from __future__ import annotations

import logging
import os
import sys

# ── Logging setup ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Ensure the project root is on sys.path so imports work
# when running `python backend/app.py` from the project root.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flask import Flask
from flask_cors import CORS

from backend import server
from backend.accounts import AccountStore
from backend.config import settings
from backend.api.login import require_login
from backend.api.routes import api_bp
from backend.conversations import ConversationStore
from backend.limits import QuestionLimits
from backend.rag.pipeline import IndexingPipeline
from backend.web import register_frontend
from backend.agents.orchestrator import JEVOrchestrator


def create_app() -> Flask:
    """Application factory."""

    app = Flask(__name__)

    # ── Flask configuration ─────────────────────────────────
    app.config["SECRET_KEY"] = settings.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = settings.MAX_CONTENT_LENGTH
    app.config["UPLOAD_FOLDER"] = settings.UPLOAD_FOLDER
    app.config["ALLOWED_EXTENSIONS"] = settings.ALLOWED_EXTENSIONS
    app.config["TOP_K"] = settings.TOP_K
    app.config["MIN_SIMILARITY"] = settings.MIN_SIMILARITY
    app.config["JEV_ENABLED"] = settings.JEV_ENABLED

    # ── CORS (other websites that may use the API) ──────────
    CORS(
        app,
        resources={r"/api/*": {"origins": settings.CORS_ORIGINS}},
        # With their visitors' logins, unless that would mean every website
        supports_credentials="*" not in settings.CORS_ORIGINS,
    )

    # ── Ensure directories exist ────────────────────────────
    os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(settings.VECTORSTORE_DIR, exist_ok=True)

    # ── Accounts and saved conversations ────────────────────
    require_login(
        app,
        AccountStore(settings.CONVERSATIONS_DB),
        sign_up=settings.ALLOW_SIGN_UP,
        origins=settings.CORS_ORIGINS,
        accounts_a_day=settings.NEW_ACCOUNTS_PER_DAY,
        address_header=settings.CLIENT_ADDRESS_HEADER,
    )
    app.config["CONVERSATIONS"] = ConversationStore(settings.CONVERSATIONS_DB)

    # ── Initialize RAG pipeline ─────────────────────────────
    logger.info("Initializing RAG pipeline …")
    pipeline = IndexingPipeline(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        embedding_model=settings.EMBEDDING_MODEL,
        persist_directory=settings.VECTORSTORE_DIR,
        collection_name=settings.COLLECTION_NAME,
        top_k=settings.TOP_K,
        min_similarity=settings.MIN_SIMILARITY,
        hybrid_search=settings.HYBRID_SEARCH,
        keyword_weight=settings.KEYWORD_WEIGHT,
        search_with_history=settings.SEARCH_WITH_HISTORY,
        rerank_model=settings.RERANK_MODEL,
        rerank_candidates=settings.RERANK_CANDIDATES,
        llm_model=settings.LLM_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
        groq_api_key=settings.GROQ_API_KEY,
        llm_provider=settings.LLM_PROVIDER,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
    )
    app.config["PIPELINE"] = pipeline
    logger.info("RAG pipeline initialized ✓")

    # Without an AI service there is nothing to use up
    if pipeline.generator.provider != "stub":
        app.config["LIMITS"] = QuestionLimits(
            settings.CONVERSATIONS_DB,
            per_person=settings.QUESTIONS_PER_PERSON,
            together=settings.QUESTIONS_TOGETHER,
        )

    # ── Initialize JEV Orchestrator (Phase 3) ────────────────
    if settings.JEV_ENABLED:
        logger.info("Initializing JEV Orchestrator …")

        # Resolve LLM client for intent detection (reuse generator's client)
        llm_client = None
        if settings.JEV_USE_LLM_INTENT and pipeline.generator._client is not None:
            llm_client = pipeline.generator._client

        orchestrator = JEVOrchestrator(
            pipeline=pipeline,
            llm_client=llm_client,
            # The generator may swap the model to suit the provider (e.g. Groq)
            llm_model=pipeline.generator.model_name,
            use_llm_intent=settings.JEV_USE_LLM_INTENT,
            max_memory_turns=settings.JEV_MAX_MEMORY_TURNS,
            verify=settings.JEV_VERIFY,
            verify_with_llm=settings.JEV_VERIFY_LLM,
            top_k=settings.TOP_K,
            min_similarity=settings.MIN_SIMILARITY,
        )
        app.config["ORCHESTRATOR"] = orchestrator
        logger.info("JEV Orchestrator initialized ✓")
    else:
        app.config["ORCHESTRATOR"] = None
        logger.info("JEV Orchestrator disabled (JEV_ENABLED=0)")

    # ── Register blueprints ─────────────────────────────────
    app.register_blueprint(api_bp)

    # ── Web page, and a description of the API ──────────────
    register_frontend(
        app,
        folder=os.path.join(PROJECT_ROOT, "frontend", "dist"),
        api_info={
            "name": "RAG Chatbot API",
            "version": "0.3.0",
            "status": "running",
            "phase": "Phase 3 — JEV Orchestration",
            "jev": "enabled" if settings.JEV_ENABLED else "disabled",
            "endpoints": {
                "health": "/api/health",
                "account": "/api/account  [GET, POST]",
                "login": "/api/login  [POST]",
                "logout": "/api/logout  [POST]",
                "upload": "/api/upload  [POST]",
                "search": "/api/search  [POST]",
                "chat": "/api/chat  [POST]",
                "documents": "/api/documents  [GET]",
                "delete_document": "/api/documents/<document_id>  [DELETE]",
                "conversations": "/api/conversations  [GET]",
                "conversation": "/api/conversations/<id>  [GET, DELETE]",
                "jev_status": "/api/jev/status  [GET]",
            },
        },
    )

    logger.info("Flask app created ✓")
    return app


# ── Run directly ─────────────────────────────────────────────
if __name__ == "__main__":
    server.run(
        create_app(),
        host=settings.HOST,
        port=settings.PORT,
        debug=settings.FLASK_DEBUG,
    )
