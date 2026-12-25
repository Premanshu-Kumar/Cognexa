"""
Saved Conversations
===================
Keeps chats in a local SQLite file, so they survive a restart.

Each exchange stores what the page needs to show it again: the answer, the
passages it was based on with their search scores, and what JEV did.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

TITLE_LENGTH = 80

# IDs become part of web addresses
VALID_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS exchanges (
    id              INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    question        TEXT NOT NULL,
    response        TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS exchanges_by_conversation ON exchanges(conversation_id);
"""


def _title(question: str) -> str:
    title = " ".join(question.split())
    return title if len(title) <= TITLE_LENGTH else title[:TITLE_LENGTH - 1].rstrip() + "…"


class ConversationStore:
    """Saves, lists, opens and deletes conversations. Safe to share between threads."""

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA secure_delete = ON")  # wipe deleted chats from the file
        return db

    def add_exchange(
        self, conversation_id: str, question: str, response: Dict[str, Any]
    ) -> None:
        """Add an exchange. The first one starts the conversation and names it."""
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO conversations (id, title, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at",
                (conversation_id, _title(question), now),
            )
            db.execute(
                "INSERT INTO exchanges (conversation_id, question, response, created_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, question, json.dumps(response, ensure_ascii=False), now),
            )

    def list(self) -> List[Dict[str, Any]]:
        """Return all conversations, the most recently used first."""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id, title, updated_at FROM conversations "
                "ORDER BY updated_at DESC, rowid DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Return a conversation with its exchanges in order, or None."""
        with closing(self._connect()) as db:
            conversation = db.execute(
                "SELECT id, title, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                return None
            rows = db.execute(
                "SELECT id, question, response, created_at FROM exchanges "
                "WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        return {
            **dict(conversation),
            "exchanges": [{**dict(row), "response": json.loads(row["response"])} for row in rows],
        }

    def delete(self, conversation_id: str) -> bool:
        """Delete a conversation. Returns False if there is none with this ID."""
        with closing(self._connect()) as db, db:
            deleted = db.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            ).rowcount
        return deleted > 0
