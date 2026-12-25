"""
Agent Memory  (Phase 3)
========================
Lightweight conversation state tracker for the JEV orchestrator.

Tracks:
  • Recent conversation turns (bounded by max_turns)
  • Tools used per turn
  • Conversation topic continuity
  • Session-level statistics
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class MemoryEntry:
    """Single conversation turn stored in memory."""
    role: str                        # "user" | "assistant"
    content: str                     # the message text
    intent: Optional[str] = None     # detected intent
    tool_used: Optional[str] = None  # which tool handled this
    timestamp: str = ""              # ISO-8601 timestamp
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "intent": self.intent,
            "tool_used": self.tool_used,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    def to_chat_message(self) -> Dict[str, str]:
        """Convert to the format expected by conversation_history."""
        return {"role": self.role, "content": self.content}


class AgentMemory:
    """
    Manages conversation state for the JEV orchestrator.

    Maintains a bounded deque of conversation turns and provides
    utilities for extracting conversation history, tracking tool usage,
    and generating session statistics.

    Usage::

        memory = AgentMemory(max_turns=20)
        memory.add_user_turn("What is the leave policy?", intent="rag_query")
        memory.add_assistant_turn("Employees get 20 days…", tool_used="rag_query")

        history = memory.get_chat_history(last_n=4)
        stats = memory.get_stats()
    """

    def __init__(self, max_turns: int = 20) -> None:
        """
        Args:
            max_turns: Maximum number of turns to keep in memory.
                       Older turns are evicted automatically.
        """
        self.max_turns = max_turns
        self._entries: Deque[MemoryEntry] = deque(maxlen=max_turns)
        self._tool_usage: Dict[str, int] = {}
        self._total_queries: int = 0

        logger.info("AgentMemory initialized (max_turns=%d)", max_turns)

    # ── Add turns ────────────────────────────────────────────

    def add_user_turn(
        self,
        content: str,
        *,
        intent: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a user message."""
        entry = MemoryEntry(
            role="user",
            content=content,
            intent=intent,
            metadata=metadata or {},
        )
        self._entries.append(entry)
        self._total_queries += 1

    def add_assistant_turn(
        self,
        content: str,
        *,
        tool_used: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record an assistant response."""
        entry = MemoryEntry(
            role="assistant",
            content=content,
            tool_used=tool_used,
            metadata=metadata or {},
        )
        self._entries.append(entry)

        # Track tool usage
        if tool_used:
            self._tool_usage[tool_used] = self._tool_usage.get(tool_used, 0) + 1

    # ── Retrieval ────────────────────────────────────────────

    def get_chat_history(
        self,
        last_n: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """
        Return conversation history in the format expected by
        the RAG pipeline (list of ``{role, content}`` dicts).

        Args:
            last_n: If set, return only the last N turns.
                    If None, return all turns.
        """
        entries = list(self._entries)
        if last_n is not None:
            entries = entries[-last_n:]
        return [e.to_chat_message() for e in entries]

    def get_entries(self, last_n: Optional[int] = None) -> List[MemoryEntry]:
        """Return raw MemoryEntry objects."""
        entries = list(self._entries)
        if last_n is not None:
            entries = entries[-last_n:]
        return entries

    def get_last_user_query(self) -> Optional[str]:
        """Return the most recent user message, or None."""
        for entry in reversed(self._entries):
            if entry.role == "user":
                return entry.content
        return None

    def get_last_intent(self) -> Optional[str]:
        """Return the intent from the most recent user turn."""
        for entry in reversed(self._entries):
            if entry.role == "user" and entry.intent:
                return entry.intent
        return None

    # ── Statistics ────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """Return session-level statistics."""
        return {
            "total_queries": self._total_queries,
            "turns_in_memory": len(self._entries),
            "max_turns": self.max_turns,
            "tool_usage": dict(self._tool_usage),
        }

    # ── Management ───────────────────────────────────────────

    def clear(self) -> None:
        """Clear all memory entries and statistics."""
        self._entries.clear()
        self._tool_usage.clear()
        self._total_queries = 0
        logger.info("AgentMemory cleared")

    @property
    def is_empty(self) -> bool:
        return len(self._entries) == 0

    @property
    def turn_count(self) -> int:
        return len(self._entries)
