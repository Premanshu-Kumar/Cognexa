"""
Reranking Module
=================
Reorders search results with a cross-encoder: a small local model that reads
the question and a chunk together, so it judges relevance better than
comparing two separate embeddings. It is slower, so it only sees the best
candidates from the first search.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class Reranker:
    """Scores question/chunk pairs with a cross-encoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        logger.info("Loading reranking model: %s …", model_name)
        self.model = CrossEncoder(model_name)

    @classmethod
    def load(cls, model_name: str) -> Optional["Reranker"]:
        """
        Load a reranker, or return None if that fails. Search still works
        without it, so a failed download should not stop the app.
        """
        try:
            return cls(model_name)
        except Exception:
            logger.exception("Could not load the reranking model; continuing without it")
            return None

    def rerank(
        self,
        query: str,
        hits: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """
        Return the ``top_k`` most relevant hits, best first, each with a
        ``rerank_score``. Keeps the original order if scoring fails.
        """
        if not hits:
            return []
        try:
            scores = self.model.predict([(query, hit["text"]) for hit in hits])
        except Exception:
            logger.exception("Reranking failed; keeping the original order")
            return hits[:top_k]

        scored = [
            {**hit, "rerank_score": round(float(score), 4)}
            for hit, score in zip(hits, scores)
        ]
        scored.sort(key=lambda hit: hit["rerank_score"], reverse=True)
        return scored[:top_k]
