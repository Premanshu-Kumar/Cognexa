"""
Retrieval Module
================
Provides a thin retrieval interface over the EmbeddingManager's search.

Phase 2 enhancements:
  • Minimum similarity score filtering
  • Clean context + source extraction
  • Hybrid search: meaning plus keywords
  • Optional reranking of the best candidates
  • Follow-up questions searched together with the question they refer to
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .context import contextualize
from .embeddings import EmbeddingManager
from .reranking import Reranker

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant document chunks for a user query.

    Wraps :class:`EmbeddingManager` search and formats results
    for downstream consumption (prompt building, API response, etc.).
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        top_k: int = 5,
        hybrid: bool = True,
        keyword_weight: float = 0.3,
        use_history: bool = True,
        reranker: Optional[Reranker] = None,
        rerank_candidates: int = 10,
    ):
        """
        Args:
            embedding_manager: Initialized EmbeddingManager instance.
            top_k:             Default number of chunks to return.
            hybrid:            Rank by keywords as well as meaning.
            keyword_weight:    How much keywords count in hybrid search.
            use_history:       Use earlier questions to search for follow-ups.
            reranker:          Reorders the results; None to skip.
            rerank_candidates: How many results the reranker reads.
        """
        self.embedding_manager = embedding_manager
        self.top_k = top_k
        self.hybrid = hybrid
        self.keyword_weight = keyword_weight
        self.use_history = use_history
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_similarity: float = 0.0,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Retrieve relevant context for a query.

        Args:
            query:          Natural-language question.
            top_k:          Override the default number of results.
            min_similarity: Discard results below this cosine similarity (0–1),
                            unless they contain a code from the query.
            conversation_history: Earlier turns, used to search for follow-ups.

        Returns:
            Dict with keys:
                query    – the original query
                search_query – what was searched for (differs for follow-ups)
                results  – list of matched chunks (text, metadata, similarity)
                context  – concatenated text of all matched chunks
                sources  – deduplicated list of source filenames
        """
        if not query or not query.strip():
            return {
                "query": query or "",
                "search_query": "",
                "results": [],
                "context": "",
                "sources": [],
            }

        k = top_k if top_k is not None else self.top_k
        search_query = query
        if self.use_history:
            search_query = contextualize(query, conversation_history)

        # The reranker chooses from more results than are finally needed
        count = max(k, self.rerank_candidates) if self.reranker else k
        if self.hybrid:
            raw_results = self.embedding_manager.hybrid_search(
                search_query, top_k=count, keyword_weight=self.keyword_weight
            )
        else:
            raw_results = self.embedding_manager.search(search_query, top_k=count)

        # Apply minimum-similarity filter
        filtered = [
            r
            for r in raw_results
            if r["similarity"] >= min_similarity or r.get("exact_match")
        ]
        if self.reranker:
            filtered = self.reranker.rerank(search_query, filtered, top_k=k)

        # Build concatenated context string and collect sources
        context_parts: List[str] = []
        sources: set[str] = set()

        for hit in filtered:
            text = hit.get("text", "").strip()
            if text:
                # Prefix each chunk with its source for better grounding
                meta = hit.get("metadata", {})
                source = meta.get("source", "unknown")
                page = f", page {meta['page']}" if "page" in meta else ""
                context_parts.append(f"[Source: {source}{page}]\n{text}")
                sources.add(source)

        context = "\n\n---\n\n".join(context_parts)

        logger.info(
            "Retrieved %d chunks (of %d raw) for query: '%.60s…'",
            len(filtered),
            len(raw_results),
            search_query,
        )

        return {
            "query": query,
            "search_query": search_query,
            "results": filtered,
            "context": context,
            "sources": sorted(sources),
        }
