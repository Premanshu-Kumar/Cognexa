"""
Keyword Search Module
======================
A small in-memory BM25 index over the stored chunks.

Embeddings are good at meaning but poor at exact terms such as "FIN-204".
Keyword scores cover that gap; see EmbeddingManager.hybrid_search.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

# Words too common to say what a question is about
STOPWORDS = frozenset(
    """
    a about all also am an and any are as at be been but by can could did do
    does for from get give had has have hello help hey hi how i if in into is
    it its just let like many may me might much must my need no not of ok on
    or our out please should so some tell than thank thanks that the their
    them then there these they this those to too up us was we were what when
    where which who whom whose why will with would yes you your
    """.split()
)

# Keeps codes and addresses whole: "fin-204", "security@meridian.example"
_TOKEN = re.compile(r"\w+(?:[-.@/]\w+)*")
_PART = re.compile(r"\w+")


def _stem(word: str) -> str:
    """Treat a plural and its singular as the same word."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> List[str]:
    """
    Split text into search terms. A compound such as "FIN-204" gives the
    whole term and its parts, so "FIN 204" still matches partly.
    """
    tokens: List[str] = []
    for token in _TOKEN.findall(text.lower()):
        parts = _PART.findall(token)
        if len(parts) > 1:
            tokens.append(token)
        tokens.extend(_stem(p) for p in parts if p not in STOPWORDS)
    return tokens


def identifiers(text: str) -> Set[str]:
    """Return the codes in a text: terms mixing letters and digits, or emails."""
    return {
        token
        for token in _TOKEN.findall(text.lower())
        if "@" in token
        or (re.search(r"\d", token) and re.search(r"[^\W\d_]", token))
    }


class KeywordIndex:
    """BM25 over a fixed list of texts. Build a new one when they change."""

    K1 = 1.2
    B = 0.75

    def __init__(self, ids: List[str], texts: List[str]):
        self._postings: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self._lengths: Dict[str, int] = {}
        for chunk_id, text in zip(ids, texts):
            tokens = tokenize(text)
            self._lengths[chunk_id] = len(tokens)
            for token, count in Counter(tokens).items():
                self._postings[token].append((chunk_id, count))
        self._average = sum(self._lengths.values()) / max(len(ids), 1) or 1.0

    def _idf(self, token: str) -> float:
        matches = len(self._postings.get(token, ()))
        return math.log(1 + (len(self._lengths) - matches + 0.5) / (matches + 0.5))

    def scores(self, query: str) -> Dict[str, float]:
        """
        Score the chunks that share a term with the query.

        Scores run from 0 to 1: roughly the share of the query found in the
        chunk, with rare terms counting for more.
        """
        weights = {token: self._idf(token) for token in tokenize(query)}
        total = sum(weights.values())
        if not total:
            return {}

        scores: Dict[str, float] = defaultdict(float)
        for token, weight in weights.items():
            for chunk_id, count in self._postings.get(token, ()):
                length = self._lengths[chunk_id] / self._average
                saturation = self.K1 * (1 - self.B + self.B * length)
                scores[chunk_id] += (
                    weight * count * (self.K1 + 1) / (count + saturation) / total
                )
        return {chunk_id: min(score, 1.0) for chunk_id, score in scores.items()}

    def containing(self, tokens: Set[str]) -> Set[str]:
        """Return the chunks that contain any of the given terms."""
        return {
            chunk_id
            for token in tokens
            for chunk_id, _ in self._postings.get(token, ())
        }
