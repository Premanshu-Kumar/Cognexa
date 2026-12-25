"""
Follow-up Questions Module
===========================
Makes a follow-up such as "And for interns?" searchable by adding the
question it refers to. Rule-based, so it needs no LLM call.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from .keyword import identifiers, tokenize

# How many earlier questions to look through for the topic
MAX_LOOKBACK = 3

_OPENER = re.compile(
    r"^\W*(and|but|or|so|then|also|what about|how about|what if)\b", re.IGNORECASE
)

_REFERENCE = re.compile(
    r"\b(it|its|they|them|their|those|these|that|this|ones?|the (same|rest|other))\b",
    re.IGNORECASE,
)

# Uses of those words that don't refer to anything said earlier
_NOT_REFERENCE = re.compile(
    r"\b(is|was|will|would|does|can) it (be |take )?"
    r"(ok|okay|possible|allowed|necessary|required|true|mandatory|compulsory|"
    r"long|legal|safe) (to|that|if|for)\b"
    r"|\bth(is|ese) (day|week|month|quarter|year)s?\b"
    r"|\bone (day|week|month|year|time)\b"
    r"|\b\w+ that (is|are|was|were|isn't|aren't|has|have|do|does|don't|doesn't)\b",
    re.IGNORECASE,
)


def is_follow_up(question: str) -> bool:
    """Guess whether a question depends on what was said before it."""
    if identifiers(question):
        return False  # names exactly what it is about
    if _OPENER.search(question):
        return True
    if _REFERENCE.search(_NOT_REFERENCE.sub(" ", question)):
        return True
    # No subject of its own: "How long do I have?"
    return len(set(tokenize(question))) <= 1


def contextualize(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Return the text to search for.

    A follow-up is prefixed with the last question that stands on its own,
    and any follow-ups in between. Other questions are returned unchanged.
    """
    if not history or not is_follow_up(question):
        return question

    earlier = [
        turn["content"]
        for turn in history
        if turn.get("role") == "user" and turn.get("content")
    ]
    # Some clients include the current question in the history
    if earlier and earlier[-1].strip() == question.strip():
        earlier.pop()

    parts = [question]
    for previous in reversed(earlier[-MAX_LOOKBACK:]):
        parts.insert(0, previous)
        if not is_follow_up(previous):
            break
    return " ".join(parts)
