"""
Database
========
The SQLite file with accounts, saved chats and the count of questions. They
share a file, so that deleting an account also deletes its chats.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    -- AUTOINCREMENT: the number of a deleted account is never used again
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    name_key   TEXT NOT NULL UNIQUE,
    password   TEXT NOT NULL,
    is_admin   INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS logins (
    token_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    owner      INTEGER REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS exchanges (
    id              INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    question        TEXT NOT NULL,
    response        TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS exchanges_by_conversation ON exchanges(conversation_id);
CREATE TABLE IF NOT EXISTS questions_asked (
    id       INTEGER PRIMARY KEY,
    -- Questions of a deleted account still count for everyone together
    user_id  INTEGER REFERENCES users(id) ON DELETE SET NULL,
    asked_at REAL NOT NULL
);
"""


def connect(path: str) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA secure_delete = ON")  # wipe deleted chats from the file
    return db


def prepare(path: str) -> None:
    """Create the file, or bring one from an earlier version up to date."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with closing(connect(path)) as db:
        db.executescript(SCHEMA)
        if "owner" not in {row["name"] for row in db.execute("PRAGMA table_info(conversations)")}:
            # Chats from before there was a login. The first account gets them.
            db.execute(
                "ALTER TABLE conversations "
                "ADD COLUMN owner INTEGER REFERENCES users(id) ON DELETE CASCADE"
            )
        db.execute("CREATE INDEX IF NOT EXISTS conversations_by_owner ON conversations(owner)")
        db.commit()
