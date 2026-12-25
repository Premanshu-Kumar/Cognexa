"""
Application Configuration
=========================
Centralizes all configuration settings, loaded from environment variables
with sensible defaults for development.
"""

import os
import secrets
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env file from project root
load_dotenv()

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent

UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", str(BASE_DIR / "uploads"))
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", str(BASE_DIR / "vectorstore"))
CONVERSATIONS_DB = os.getenv("CONVERSATIONS_DB", str(BASE_DIR / "data" / "conversations.db"))

# ──────────────────────────────────────────────
# File Upload
# ──────────────────────────────────────────────
ALLOWED_EXTENSIONS = {"pdf", "txt", "docx"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

# ──────────────────────────────────────────────
# Text Chunking
# ──────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# ──────────────────────────────────────────────
# Embedding Model
# ──────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ──────────────────────────────────────────────
# Vector Store (ChromaDB)
# ──────────────────────────────────────────────
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_documents")

# ──────────────────────────────────────────────
# Retrieval
# ──────────────────────────────────────────────
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.0"))
HYBRID_SEARCH = os.getenv("HYBRID_SEARCH", "1") == "1"
KEYWORD_WEIGHT = float(os.getenv("KEYWORD_WEIGHT", "0.3"))
SEARCH_WITH_HISTORY = os.getenv("SEARCH_WITH_HISTORY", "1") == "1"
# Set RERANK_MODEL to nothing to switch reranking off
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "10"))

# ──────────────────────────────────────────────
# LLM (Phase 2)
# ──────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")  # auto | openai | groq | stub
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))

# ──────────────────────────────────────────────
# JEV Orchestration (Phase 3)
# ──────────────────────────────────────────────
JEV_ENABLED = os.getenv("JEV_ENABLED", "1") == "1"
JEV_USE_LLM_INTENT = os.getenv("JEV_USE_LLM_INTENT", "0") == "1"
# Check answers against their sources; the LLM check costs extra requests
JEV_VERIFY = os.getenv("JEV_VERIFY", "1") == "1"
JEV_VERIFY_LLM = os.getenv("JEV_VERIFY_LLM", "1") == "1"
JEV_MAX_MEMORY_TURNS = int(os.getenv("JEV_MAX_MEMORY_TURNS", "20"))

# ──────────────────────────────────────────────
# Flask
# ──────────────────────────────────────────────
FLASK_ENV = os.getenv("FLASK_ENV", "development")
# Debug mode lets anyone who can reach the server run code, so it is opt-in
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "0") == "1"
SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)

# Local-only unless HOST is set to 0.0.0.0
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "5000"))

# Behind a proxy, the header in which it names the visitor's address. Only set it
# if the proxy always overwrites this header, or visitors could make one up. The
# proxy also has to provide HTTPS: logins then only work with it.
CLIENT_ADDRESS_HEADER = os.getenv("CLIENT_ADDRESS_HEADER", "").strip()

# Lets anyone who can open the page create an account. The first one always can.
ALLOW_SIGN_UP = os.getenv("ALLOW_SIGN_UP", "1") == "1"


def _limit(name: str, default: str) -> Optional[int]:
    """A number, or None (no limit) if the setting is empty."""
    value = os.getenv(name, default).strip()
    return int(value) if value else None


# Limits for 24 hours. The admin has none.
QUESTIONS_PER_PERSON = _limit("QUESTIONS_PER_PERSON", "10")
QUESTIONS_TOGETHER = _limit("QUESTIONS_TOGETHER", "30")
NEW_ACCOUNTS_PER_DAY = _limit("NEW_ACCOUNTS_PER_DAY", "20")

# Other websites whose pages may use the API for a person who is logged in.
# Cognexa's own page doesn't need this.
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
