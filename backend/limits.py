"""
Question Limits
===============
Each question costs requests to the AI service, which allows only so many a
day. Limits keep one person from using them all, and all others together from
leaving none for the admin, who has no limit.

A question counts for 24 hours, so there is no moment at which everyone can
start again.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import time
from contextlib import closing
from typing import Any, Dict, Optional

from backend import database

logger = logging.getLogger(__name__)

DAY = 24 * 60 * 60


class LimitReached(Exception):
    """No more questions for now. The message is meant for the person."""


def _in(seconds: float) -> str:
    minutes = max(1, math.ceil(seconds / 60))
    if minutes < 60:
        return f"in {minutes} minute{'s' if minutes > 1 else ''}"
    hours = math.ceil(minutes / 60)
    return f"in about {hours} hour{'s' if hours > 1 else ''}"


class QuestionLimits:
    """
    Counts the questions of the last 24 hours. Safe to share between threads.

    ``per_person`` and ``together`` are how many questions one person, and
    everyone but the admin together, can ask. None means no limit.
    """

    def __init__(self, path: str, per_person: Optional[int], together: Optional[int]) -> None:
        self._path = path
        self._per_person = per_person
        self._together = together
        database.prepare(path)

    def _state(self, db: sqlite3.Connection, user: Dict[str, Any], now: float) -> Dict[str, Any]:
        """Return the state of the limit that is reached first, or {} without limits."""
        states = []
        for shared, most in ((False, self._per_person), (True, self._together)):
            if most is None:
                continue
            times = [row["asked_at"] for row in db.execute(
                "SELECT asked_at FROM questions_asked "
                "WHERE asked_at > ? AND (? OR user_id = ?) ORDER BY asked_at DESC",
                (now - DAY, shared, user["id"]),
            )]
            left, wait, message = max(0, most - len(times)), 0.0, None
            if most <= 0:
                wait, message = math.inf, "Only the admin can ask questions at the moment."
            elif left == 0:
                wait = times[most - 1] + DAY - now
                if shared:
                    used = "The questions for everyone together are"
                else:
                    used = f"Your {most} questions are" if most > 1 else "Your question is"
                message = f"{used} used up for now. You can ask the next one {_in(wait)}."
            state = {"left": left, "of": most, "shared": shared, "message": message}
            states.append((left, -wait, shared, state))
        return min(states, key=lambda entry: entry[:3])[3] if states else {}

    def state(self, user: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Return how many questions are ``left``, ``of`` how many, whether that is
        ``shared`` by everyone, and a ``message`` if none are. None: no limit.
        """
        if user["admin"]:
            return None
        with closing(database.connect(self._path)) as db:
            return self._state(db, user, time.time()) or None

    def take(self, user: Dict[str, Any]) -> Optional[int]:
        """
        Count a question before it is answered, so that many at once can't get
        past the limit. Returns what give_back() needs, or None for the admin.
        """
        if user["admin"]:
            return None
        now = time.time()
        with closing(database.connect(self._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            message = self._state(db, user, now).get("message")
            if message:
                raise LimitReached(message)
            db.execute("DELETE FROM questions_asked WHERE asked_at <= ?", (now - DAY,))
            return db.execute(
                "INSERT INTO questions_asked (user_id, asked_at) VALUES (?, ?)", (user["id"], now)
            ).lastrowid

    def give_back(self, taken: int) -> None:
        """Don't count a question after all. A problem here never costs the answer."""
        try:
            with closing(database.connect(self._path)) as db, db:
                db.execute("DELETE FROM questions_asked WHERE id = ?", (taken,))
        except sqlite3.Error:
            logger.exception("Could not give back a question")
