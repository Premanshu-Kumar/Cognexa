"""
Saved Conversations
===================
Keeps chats in a local SQLite file, so they survive a restart.

Each exchange stores what the page needs to show it again: the answer, the
passages it was based on with their search scores, and what JEV did.

Every chat belongs to an account, and is only found together with its owner.
"""

from __future__ import annotations

import json
import re
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.database import connect, prepare

TITLE_LENGTH = 80

# IDs become part of web addresses
VALID_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _title(question: str) -> str:
    title = " ".join(question.split())
    return title if len(title) <= TITLE_LENGTH else title[:TITLE_LENGTH - 1].rstrip() + "…"


class ConversationStore:
    """Saves, lists, opens and deletes conversations. Safe to share between threads."""

    def __init__(self, path: str) -> None:
        self.path = path
        prepare(path)

    def add_exchange(
        self,
        conversation_id: str,
        question: str,
        response: Dict[str, Any],
        owner: Optional[int] = None,
    ) -> None:
        """
        Add an exchange. The first one starts the conversation and names it.
        Raises PermissionError if the conversation is someone else's.
        """
        now = datetime.now(timezone.utc).isoformat()
        with closing(connect(self.path)) as db, db:
            saved = db.execute(
                "INSERT INTO conversations (id, title, updated_at, owner) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at "
                "WHERE owner IS excluded.owner",
                (conversation_id, _title(question), now, owner),
            ).rowcount
            if not saved:
                raise PermissionError("This conversation belongs to someone else")
            db.execute(
                "INSERT INTO exchanges (conversation_id, question, response, created_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, question, json.dumps(response, ensure_ascii=False), now),
            )

    def list(self, owner: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return the owner's conversations, the most recently used first."""
        with closing(connect(self.path)) as db:
            rows = db.execute(
                "SELECT id, title, updated_at FROM conversations WHERE owner IS ? "
                "ORDER BY updated_at DESC, rowid DESC",
                (owner,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get(
        self, conversation_id: str, owner: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        """Return a conversation with its exchanges in order, or None."""
        with closing(connect(self.path)) as db:
            conversation = db.execute(
                "SELECT id, title, updated_at FROM conversations WHERE id = ? AND owner IS ?",
                (conversation_id, owner),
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

    def delete(self, conversation_id: str, owner: Optional[int] = None) -> bool:
        """Delete a conversation. Returns False if the owner has none with this ID."""
        with closing(connect(self.path)) as db, db:
            deleted = db.execute(
                "DELETE FROM conversations WHERE id = ? AND owner IS ?", (conversation_id, owner)
            ).rowcount
        return deleted > 0
