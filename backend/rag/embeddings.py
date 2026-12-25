"""
Embedding & Vector Store Module
================================
Generates dense vector embeddings with Sentence Transformers and
manages a ChromaDB collection for persistent storage and similarity search.

The embedding model (default: ``all-MiniLM-L6-v2``) runs locally —
no external API key is required for indexing or retrieval.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

from .keyword import KeywordIndex, identifiers

logger = logging.getLogger(__name__)

# Text some models were trained to expect before (queries, documents).
# Leaving it out makes their results noticeably worse.
_PREFIXES = {
    "bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "e5-small-v2": ("query: ", "passage: "),
    "e5-base-v2": ("query: ", "passage: "),
}


class EmbeddingManager:
    """
    Generates embeddings and manages the ChromaDB vector store.

    Responsibilities:
        • Load and cache the SentenceTransformer model
        • Create / open a persistent ChromaDB collection
        • Index document chunks (embed + store)
        • Similarity search over stored chunks
        • Collection statistics & document deletion
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        persist_directory: str = "./vectorstore",
        collection_name: str = "rag_documents",
    ):
        self.model_name = model_name
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        self._query_prefix, self._document_prefix = _PREFIXES.get(
            model_name.rsplit("/", 1)[-1], ("", "")
        )

        # Keyword index, rebuilt on the next search after a change
        self._version = 0
        self._keyword_index: Optional[Tuple[Tuple[int, int], KeywordIndex]] = None

        # ── Load embedding model ────────────────────────────
        logger.info("Loading embedding model: %s …", model_name)
        self.model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded  (dim=%d)", self.model.get_embedding_dimension())

        # ── Initialize ChromaDB ─────────────────────────────
        logger.info("Opening ChromaDB at: %s", persist_directory)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "Collection '%s' ready — %d vectors stored",
            collection_name,
            self.collection.count(),
        )

    # ── Embedding generation ─────────────────────────────────

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Encode a batch of document texts into dense vectors.

        Args:
            texts: Plain-text strings to embed.

        Returns:
            List of float vectors (one per input text).
        """
        logger.info("Generating embeddings for %d text(s) …", len(texts))
        embeddings = self.model.encode(
            [self._document_prefix + text for text in texts],
            show_progress_bar=len(texts) > 50,
            batch_size=64,
        )
        return embeddings.tolist()

    def _encode_query(self, query: str) -> Any:
        return self.model.encode([self._query_prefix + query])[0]

    # ── Indexing ─────────────────────────────────────────────

    def add_documents(
        self,
        chunks: List[Dict[str, Any]],
        document_id: str,
    ) -> Dict[str, Any]:
        """
        Embed and index a list of document chunks.

        Args:
            chunks:      Each dict must have ``text`` and ``metadata`` keys.
            document_id: Unique ID for the source document (used as ID prefix).

        Returns:
            Result dict with ``success``, ``chunks_added``, and ``total_chunks``.
        """
        if not chunks:
            return {"success": False, "error": "No chunks to index", "chunks_added": 0}

        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        ids = [f"{document_id}__chunk_{i}" for i in range(len(chunks))]

        # Ensure all metadata values are ChromaDB-compatible (str, int, float, bool)
        sanitized_meta = [
            {**self._sanitize_metadata(m), "document_id": document_id}
            for m in metadatas
        ]

        embeddings = self.generate_embeddings(texts)

        # ChromaDB rejects batches above a fixed size, so add in slices
        batch = self.client.get_max_batch_size()
        try:
            for i in range(0, len(ids), batch):
                self.collection.add(
                    ids=ids[i:i + batch],
                    embeddings=embeddings[i:i + batch],
                    documents=texts[i:i + batch],
                    metadatas=sanitized_meta[i:i + batch],
                )
        except Exception:
            # Don't leave a half-indexed document behind
            self.delete_document(document_id)
            raise
        finally:
            self._version += 1

        total = self.collection.count()
        logger.info(
            "Indexed %d chunks (document=%s). Collection total: %d",
            len(chunks),
            document_id,
            total,
        )
        return {
            "success": True,
            "chunks_added": len(chunks),
            "total_chunks": total,
            "document_id": document_id,
        }

    # ── Search ───────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve the most relevant chunks for a query.

        Args:
            query: Natural-language question or search string.
            top_k: Maximum number of results.

        Returns:
            List of result dicts with ``text``, ``metadata``,
            ``distance`` (cosine), and ``similarity`` (1 − distance).
        """
        if self.collection.count() == 0:
            logger.warning("Search called on empty collection")
            return []

        vector = self._encode_query(query)
        hits = list(self._nearest(vector, top_k).values())
        logger.info("Search returned %d results for query: '%.60s…'", len(hits), query)
        return hits

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        keyword_weight: float = 0.3,
    ) -> List[Dict[str, Any]]:
        """
        Rank chunks by meaning and by shared keywords together.

        The rank is ``similarity + keyword_weight * keyword_score``, where
        the keyword score runs from 0 to 1.

        Returns:
            Same as :meth:`search`, plus ``keyword_score`` and ``exact_match``
            (the chunk contains a code from the query, such as "FIN-204").
        """
        if self.collection.count() == 0:
            logger.warning("Search called on empty collection")
            return []

        # Take more candidates than needed, since the two rankings differ
        pool = max(4 * top_k, 20)
        vector = self._encode_query(query)
        hits = self._nearest(vector, pool)

        index = self._get_keyword_index()
        keyword_scores = index.scores(query)
        exact = index.containing(identifiers(query))
        best = sorted(keyword_scores, key=keyword_scores.get, reverse=True)[:pool]
        hits.update(self._fetch(vector, [i for i in best if i not in hits]))

        for chunk_id, hit in hits.items():
            hit["keyword_score"] = round(keyword_scores.get(chunk_id, 0.0), 4)
            hit["exact_match"] = chunk_id in exact

        ranked = sorted(
            hits.values(),
            key=lambda h: h["similarity"] + keyword_weight * h["keyword_score"],
            reverse=True,
        )[:top_k]
        logger.info(
            "Hybrid search returned %d results for query: '%.60s…'", len(ranked), query
        )
        return ranked

    def _nearest(self, vector: Any, count: int) -> Dict[str, Dict[str, Any]]:
        """Return the chunks closest to a vector by ID, best first."""
        found = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(count, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        return {
            chunk_id: self._hit(text, meta, distance)
            for chunk_id, text, meta, distance in zip(
                found["ids"][0],
                found["documents"][0],
                found["metadatas"][0],
                found["distances"][0],
            )
        }

    def _fetch(self, vector: Any, ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Return specific chunks, with their distance to a vector."""
        if not ids:
            return {}
        found = self.collection.get(
            ids=ids, include=["documents", "metadatas", "embeddings"]
        )
        hits = {}
        for chunk_id, text, meta, embedding in zip(
            found["ids"], found["documents"], found["metadatas"], found["embeddings"]
        ):
            norm = np.linalg.norm(vector) * np.linalg.norm(embedding)
            distance = 1 - float(np.dot(vector, embedding)) / float(norm or 1)
            hits[chunk_id] = self._hit(text, meta, distance)
        return hits

    @staticmethod
    def _hit(text: str, meta: Any, distance: float) -> Dict[str, Any]:
        return {
            "text": text,
            "metadata": meta or {},
            "distance": distance,
            "similarity": round(1 - distance, 4),
        }

    def _get_keyword_index(self) -> KeywordIndex:
        """Return the keyword index, rebuilding it if the chunks changed."""
        # The count also catches most changes made by another process
        key = (self._version, self.collection.count())
        cached = self._keyword_index
        if cached is None or cached[0] != key:
            data = self.collection.get(include=["documents"])
            cached = (key, KeywordIndex(data["ids"], data["documents"]))
            self._keyword_index = cached
        return cached[1]

    # ── Collection management ────────────────────────────────

    def get_collection_stats(self) -> Dict[str, Any]:
        """Return summary statistics for the active collection."""
        return {
            "collection_name": self.collection_name,
            "total_documents": len(self.list_documents()),
            "total_chunks": self.collection.count(),
            "embedding_model": self.model_name,
            "embedding_dimension": self.model.get_embedding_dimension(),
            "persist_directory": self.persist_directory,
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return one summary per indexed document, newest first."""
        data = self.collection.get(include=["metadatas"])
        documents: Dict[str, Dict[str, Any]] = {}

        for chunk_id, meta in zip(data["ids"], data["metadatas"]):
            meta = meta or {}
            # The ID prefix also covers chunks indexed before document_id
            # was stored in the metadata
            document_id = chunk_id.rsplit("__chunk_", 1)[0]
            doc = documents.setdefault(document_id, {
                "document_id": document_id,
                "source": meta.get("source", "unknown"),
                "file_type": meta.get("file_type"),
                "file_size_bytes": meta.get("file_size_bytes"),
                "ingested_at": meta.get("ingested_at"),
                "content_hash": meta.get("content_hash"),
                "chunks": 0,
            })
            doc["chunks"] += 1

        return sorted(
            documents.values(),
            key=lambda d: d["ingested_at"] or "",
            reverse=True,
        )

    def delete_document(self, document_id: str) -> Dict[str, Any]:
        """
        Remove all chunks that belong to *document_id*.

        Matching is done by ID prefix (``<document_id>__chunk_``).
        """
        try:
            # Fetch all IDs in the collection and filter by prefix
            all_data = self.collection.get(include=[])
            matching_ids = [
                cid for cid in all_data["ids"] if cid.startswith(f"{document_id}__chunk_")
            ]
            batch = self.client.get_max_batch_size()
            for i in range(0, len(matching_ids), batch):
                self.collection.delete(ids=matching_ids[i:i + batch])
            self._version += 1
            if matching_ids:
                logger.info("Deleted %d chunks for document %s", len(matching_ids), document_id)
            return {"success": True, "deleted_count": len(matching_ids)}
        except Exception as exc:
            logger.error("Failed to delete document %s: %s", document_id, exc)
            return {"success": False, "error": str(exc), "deleted_count": 0}

    def reset_collection(self) -> Dict[str, Any]:
        """Delete and recreate the collection (use with caution)."""
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._version += 1
            logger.info("Collection '%s' has been reset", self.collection_name)
            return {"success": True, "message": "Collection reset"}
        except Exception as exc:
            logger.error("Failed to reset collection: %s", exc)
            return {"success": False, "error": str(exc)}

    # ── helpers ──────────────────────────────────────────────

    @staticmethod
    def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ensure every metadata value is a ChromaDB-compatible primitive
        (str | int | float | bool).  Non-primitive values are cast to str.
        """
        sanitized = {}
        for key, value in meta.items():
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized
