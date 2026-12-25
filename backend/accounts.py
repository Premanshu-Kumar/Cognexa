"""
Accounts
========
Who may use Cognexa. Passwords are stored as scrypt hashes, and logins as
hashes of a random token, so a copy of the database lets nobody log in.

Someone forgot their password? Set a new one on the computer that runs Cognexa:
    python -m backend.accounts "their name"
"""

from __future__ import annotations

import hashlib
import re
import secrets
import sys
import time
import unicodedata
from contextlib import closing
from datetime import datetime, timedelta, timezone
from getpass import getpass
from typing import Any, Dict, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

from backend import database

LOGIN_DAYS = 30
MIN_PASSWORD, MAX_PASSWORD = 10, 200
_NAME = re.compile(r"[\w.@-][\w .@-]{0,38}[\w.@-]")

User = Dict[str, Any]


class AccountError(Exception):
    """Something the person can put right. The message is meant for them."""

    status = 400


class TooManyAccounts(AccountError):
    status = 429


def _clean(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).split())


def _hash(token: str) -> str:
    # Tokens are long and random, so unlike passwords they need no slow hash
    return hashlib.sha256(token.encode()).hexdigest()


def _hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD:
        raise AccountError(f"Use a password with at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AccountError(f"Use a password with at most {MAX_PASSWORD} characters.")
    return generate_password_hash(password)


# Checked when there is no such account, so that the answer takes equally long
_NOBODY = generate_password_hash(secrets.token_hex())


class AccountStore:
    """Creates, checks and deletes accounts and logins. Safe to share between threads."""

    def __init__(self, path: str) -> None:
        self.path = path
        database.prepare(path)

    def _find(self, where: str, value: Any) -> Optional[Dict[str, Any]]:
        with closing(database.connect(self.path)) as db:
            row = db.execute(f"SELECT * FROM users WHERE {where} = ?", (value,)).fetchone()
        return dict(row) if row else None

    @staticmethod
    def _public(row: Any) -> User:
        return {"id": row["id"], "name": row["name"], "admin": bool(row["is_admin"])}

    # ── Accounts ─────────────────────────────────────────────

    def is_empty(self) -> bool:
        with closing(database.connect(self.path)) as db:
            return db.execute("SELECT 1 FROM users").fetchone() is None

    def create(
        self,
        name: str,
        password: str,
        only_first: bool = False,
        most_a_day: Optional[int] = None,
    ) -> User:
        """
        Create an account. The first one is the admin, and gets the chats that
        were saved before there was a login. ``most_a_day`` limits the others.
        """
        name = _clean(name)
        if not _NAME.fullmatch(name):
            raise AccountError(
                "Use a name of 2 to 40 characters: letters, digits, spaces and . _ - @"
            )
        password_hash = _hash_password(password)
        now = datetime.now(timezone.utc)
        with closing(database.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")  # two people can't both be the first
            first = db.execute("SELECT 1 FROM users").fetchone() is None
            if only_first and not first:
                raise AccountError("New accounts are switched off.")
            if db.execute("SELECT 1 FROM users WHERE name_key = ?", (name.casefold(),)).fetchone():
                raise AccountError("This name is taken. Choose another one, or log in.")
            if most_a_day is not None and not first:
                new = db.execute(
                    "SELECT count(*) FROM users WHERE is_admin = 0 AND created_at > ?",
                    ((now - timedelta(days=1)).isoformat(),),
                ).fetchone()[0]
                if new >= most_a_day:
                    raise TooManyAccounts(
                        "Too many accounts were created in the last 24 hours. Try again tomorrow."
                    )
            user_id = db.execute(
                "INSERT INTO users (name, name_key, password, is_admin, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (name, name.casefold(), password_hash, first, now.isoformat()),
            ).lastrowid
            if first:
                db.execute("UPDATE conversations SET owner = ? WHERE owner IS NULL", (user_id,))
        return {"id": user_id, "name": name, "admin": first}

    def check(self, name: str, password: str) -> Optional[User]:
        """Return the account if the password is right, else None."""
        row = self._find("name_key", _clean(name).casefold())
        right = check_password_hash(
            row["password"] if row else _NOBODY, password[:MAX_PASSWORD + 1]
        )
        return self._public(row) if row and right else None

    def find(self, name: str) -> Optional[User]:
        row = self._find("name_key", _clean(name).casefold())
        return self._public(row) if row else None

    def list(self) -> List[User]:
        with closing(database.connect(self.path)) as db:
            return [self._public(row) for row in db.execute("SELECT * FROM users ORDER BY name_key")]

    def set_password(self, user_id: int, password: str) -> None:
        """Change a password. Everyone who was logged in with the old one is logged out."""
        password_hash = _hash_password(password)
        with closing(database.connect(self.path)) as db, db:
            db.execute("UPDATE users SET password = ? WHERE id = ?", (password_hash, user_id))
            db.execute("DELETE FROM logins WHERE user_id = ?", (user_id,))

    def delete(self, user_id: int) -> bool:
        """Delete an account with its logins and chats. False if there is none."""
        with closing(database.connect(self.path)) as db, db:
            return db.execute("DELETE FROM users WHERE id = ?", (user_id,)).rowcount > 0

    # ── Logins ───────────────────────────────────────────────

    def log_in(self, user_id: int) -> str:
        """Start a login and return its token, which only the browser keeps."""
        token = secrets.token_urlsafe(32)
        now = time.time()
        with closing(database.connect(self.path)) as db, db:
            db.execute("DELETE FROM logins WHERE expires_at < ?", (now,))
            db.execute(
                "INSERT INTO logins (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                (_hash(token), user_id, now + LOGIN_DAYS * 86400),
            )
        return token

    def user_of(self, token: Optional[str]) -> Optional[User]:
        """Return the account that is logged in with this token, or None."""
        if not token:
            return None
        with closing(database.connect(self.path)) as db:
            row = db.execute(
                "SELECT users.* FROM logins JOIN users ON users.id = logins.user_id "
                "WHERE token_hash = ? AND expires_at >= ?",
                (_hash(token), time.time()),
            ).fetchone()
        return self._public(row) if row else None

    def log_out(self, token: Optional[str]) -> None:
        with closing(database.connect(self.path)) as db, db:
            db.execute("DELETE FROM logins WHERE token_hash = ?", (_hash(token or ""),))


def main(arguments: List[str]) -> None:
    from backend.config import settings

    if len(arguments) != 1:
        raise SystemExit('Usage: python -m backend.accounts "name"')
    store = AccountStore(settings.CONVERSATIONS_DB)
    user = store.find(arguments[0])
    if user is None:
        names = ", ".join(u["name"] for u in store.list()) or "none yet"
        raise SystemExit(f"There is no account with this name. Accounts: {names}")
    password = getpass(f"New password for {user['name']}: ")
    if password != getpass("The same again: "):
        raise SystemExit("These were different. Nothing was changed.")
    try:
        store.set_password(user["id"], password)
    except AccountError as error:
        raise SystemExit(f"{error} Nothing was changed.")
    print(f"Done. {user['name']} can log in with the new password.")


if __name__ == "__main__":
    main(sys.argv[1:])
