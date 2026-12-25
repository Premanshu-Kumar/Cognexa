"""
Tool Registry  (Phase 3)
=========================
Defines the tools that the JEV orchestrator can invoke.

Each tool wraps a specific capability:
    RAGTool           — Full RAG pipeline (retrieve + generate)
    SummarizeTool     — Document summarization via RAG
    CompareTool       — Compare/contrast topics via RAG
    GreetingTool      — Friendly greeting responses
    ClarificationTool — Asks the user to rephrase
    OutOfScopeTool    — Polite decline for unsupported requests

The ToolRegistry manages tool registration, lookup, and listing.
"""

from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ..rag.generation import OnEvent

logger = logging.getLogger(__name__)


# ── Base class ───────────────────────────────────────────────

class BaseTool(ABC):
    """Abstract base class for all JEV tools."""

    name: str = "base_tool"
    description: str = "Base tool"

    @abstractmethod
    def execute(
        self,
        query: str,
        *,
        pipeline: Any = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
        min_similarity: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute the tool and return a result.

        Args:
            query:                The user's query.
            pipeline:             The IndexingPipeline instance.
            conversation_history: Optional prior turns.
            top_k:                Number of chunks to retrieve.
            min_similarity:       Minimum cosine similarity threshold.
            on_event:             Gets the answer piece by piece (tools that
                                  use the LLM only).

        Returns:
            Dict with at least: answer, sources, tool_used, success.
        """
        ...

    def _base_result(self, **kwargs: Any) -> Dict[str, Any]:
        """Build a result dict with standard fields."""
        return {
            "tool_used": self.name,
            "success": True,
            **kwargs,
        }


# ── RAG Tool ─────────────────────────────────────────────────

class RAGTool(BaseTool):
    """
    Standard RAG query tool.

    Delegates to the existing IndexingPipeline.query() method,
    preserving all retrieval + generation behaviour from Phase 2.
    """

    name = "rag_query"
    description = "Answer questions using the knowledge base via retrieval-augmented generation."

    def execute(
        self,
        query: str,
        *,
        pipeline: Any = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
        min_similarity: float = 0.0,
        on_event: Optional[OnEvent] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if pipeline is None:
            return self._base_result(
                success=False,
                answer="RAG pipeline is not available.",
                sources=[],
                error="Pipeline not initialized",
            )

        result = pipeline.query(
            question=query,
            top_k=top_k,
            min_similarity=min_similarity,
            conversation_history=conversation_history,
            on_event=on_event,
        )

        return self._base_result(
            success=result.get("success", False),
            answer=result.get("answer", ""),
            sources=result.get("sources", []),
            results=result.get("results", []),
            context=result.get("context", ""),
            generation_query=query,
            result_count=result.get("result_count", 0),
            model=result.get("model"),
            provider=result.get("provider"),
            tokens_used=result.get("tokens_used"),
            error=result.get("error"),
        )


# ── Summarize Tool ───────────────────────────────────────────

class SummarizeTool(BaseTool):
    """
    Summarization tool.

    Uses the RAG pipeline with a modified query to generate summaries
    from the knowledge base.
    """

    name = "summarize"
    description = "Summarize documents or topics from the knowledge base."

    def execute(
        self,
        query: str,
        *,
        pipeline: Any = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 8,
        min_similarity: float = 0.0,
        on_event: Optional[OnEvent] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if pipeline is None:
            return self._base_result(
                success=False,
                answer="RAG pipeline is not available.",
                sources=[],
                error="Pipeline not initialized",
            )

        # Retrieve with higher top_k for comprehensive summaries
        retrieval = pipeline.retriever.retrieve(
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
            conversation_history=conversation_history,
        )

        if not retrieval["context"]:
            return self._base_result(
                answer=(
                    "I don't have enough information in the knowledge base "
                    "to generate a summary on that topic. "
                    "Please upload relevant documents first."
                ),
                sources=[],
                result_count=0,
            )

        # Generate with summarization instruction
        summary_query = (
            f"Please provide a comprehensive summary of the following topic: {query}. "
            f"Cover all key points mentioned in the context."
        )

        generation = pipeline.generator.generate(
            query=summary_query,
            context=retrieval["context"],
            sources=retrieval["sources"],
            conversation_history=conversation_history,
            on_event=on_event,
        )

        return self._base_result(
            answer=generation.get("answer", ""),
            sources=generation.get("sources", retrieval["sources"]),
            results=retrieval.get("results", []),
            context=retrieval["context"],
            generation_query=summary_query,
            result_count=len(retrieval.get("results", [])),
            model=generation.get("model"),
            provider=generation.get("provider"),
            tokens_used=generation.get("tokens_used"),
            error=generation.get("error"),
        )


# ── Compare Tool ─────────────────────────────────────────────

class CompareTool(BaseTool):
    """
    Comparison tool.

    Uses the RAG pipeline to retrieve context about multiple topics
    and generates a structured comparison.
    """

    name = "compare"
    description = "Compare and contrast topics from the knowledge base."

    def execute(
        self,
        query: str,
        *,
        pipeline: Any = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 8,
        min_similarity: float = 0.0,
        on_event: Optional[OnEvent] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if pipeline is None:
            return self._base_result(
                success=False,
                answer="RAG pipeline is not available.",
                sources=[],
                error="Pipeline not initialized",
            )

        # Retrieve with higher top_k to cover both comparison subjects
        retrieval = pipeline.retriever.retrieve(
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
            conversation_history=conversation_history,
        )

        if not retrieval["context"]:
            return self._base_result(
                answer=(
                    "I don't have enough information in the knowledge base "
                    "to make that comparison. "
                    "Please upload relevant documents first."
                ),
                sources=[],
                result_count=0,
            )

        # Generate with comparison instruction
        compare_query = (
            f"Please compare and contrast the following based on the context: {query}. "
            f"Structure your answer with similarities and differences."
        )

        generation = pipeline.generator.generate(
            query=compare_query,
            context=retrieval["context"],
            sources=retrieval["sources"],
            conversation_history=conversation_history,
            on_event=on_event,
        )

        return self._base_result(
            answer=generation.get("answer", ""),
            sources=generation.get("sources", retrieval["sources"]),
            results=retrieval.get("results", []),
            context=retrieval["context"],
            generation_query=compare_query,
            result_count=len(retrieval.get("results", [])),
            model=generation.get("model"),
            provider=generation.get("provider"),
            tokens_used=generation.get("tokens_used"),
            error=generation.get("error"),
        )


# ── Greeting Tool ────────────────────────────────────────────

class GreetingTool(BaseTool):
    """Returns a friendly greeting. No retrieval needed."""

    name = "greeting"
    description = "Respond to greetings politely."

    _RESPONSES = [
        "Hello! 👋 I'm your knowledge assistant. Ask me anything about the uploaded documents!",
        "Hi there! I'm ready to help you find information from your knowledge base. What would you like to know?",
        "Hey! 👋 How can I help you today? Feel free to ask questions about your documents.",
        "Greetings! I'm here to assist you with questions about your uploaded documents.",
    ]

    _THANKS_RESPONSES = [
        "You're welcome! Let me know if you have more questions. 😊",
        "Happy to help! Feel free to ask anything else.",
        "Glad I could help! I'm here if you need anything else.",
    ]

    _GOODBYE_RESPONSES = [
        "Goodbye! Feel free to come back anytime. 👋",
        "See you later! I'll be here when you need me.",
        "Bye! Have a great day! 👋",
    ]

    def execute(
        self,
        query: str,
        *,
        pipeline: Any = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        lower = query.lower().strip()

        if any(w in lower for w in ("thank", "thanks", "thx", "cheers")):
            answer = random.choice(self._THANKS_RESPONSES)
        elif any(w in lower for w in ("bye", "goodbye", "see you")):
            answer = random.choice(self._GOODBYE_RESPONSES)
        else:
            answer = random.choice(self._RESPONSES)

        return self._base_result(
            answer=answer,
            sources=[],
            result_count=0,
            model=None,
            provider="system",
            tokens_used=None,
        )


# ── Clarification Tool ──────────────────────────────────────

class ClarificationTool(BaseTool):
    """Asks the user to rephrase their query."""

    name = "clarification"
    description = "Request clarification for ambiguous queries."

    def execute(
        self,
        query: str,
        *,
        pipeline: Any = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        answer = (
            "I'd be happy to help, but could you please provide more detail? "
            "Try asking a specific question about the uploaded documents, for example:\n"
            "• \"What is the company's leave policy?\"\n"
            "• \"Summarize the key points from the handbook\"\n"
            "• \"How many annual leave days do employees get?\""
        )

        return self._base_result(
            answer=answer,
            sources=[],
            result_count=0,
            model=None,
            provider="system",
            tokens_used=None,
        )


# ── Out-of-Scope Tool ───────────────────────────────────────

class OutOfScopeTool(BaseTool):
    """Politely declines unsupported requests."""

    name = "out_of_scope"
    description = "Decline requests that are outside the system's capabilities."

    def execute(
        self,
        query: str,
        *,
        pipeline: Any = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        answer = (
            "I'm a domain-specific Q&A assistant designed to answer questions "
            "from uploaded documents. Unfortunately, I can't help with that request.\n\n"
            "Here's what I can do:\n"
            "• Answer questions from your knowledge base\n"
            "• Summarize document content\n"
            "• Compare topics from your documents\n\n"
            "Please try asking a question about your uploaded documents!"
        )

        return self._base_result(
            answer=answer,
            sources=[],
            result_count=0,
            model=None,
            provider="system",
            tokens_used=None,
        )


# ── Tool Registry ────────────────────────────────────────────

class ToolRegistry:
    """
    Manages tool registration and lookup.

    Usage::

        registry = ToolRegistry()
        registry.register(RAGTool())
        tool = registry.get("rag_query")
        result = tool.execute("How many leave days?", pipeline=pipeline)
    """

    def __init__(self) -> None:
        self._tools: Dict[str, BaseTool] = {}
        logger.info("ToolRegistry initialized")

    def register(self, tool: BaseTool) -> None:
        """Register a tool by its name."""
        self._tools[tool.name] = tool
        logger.info("Registered tool: %s", tool.name)

    def get(self, name: str) -> Optional[BaseTool]:
        """Retrieve a tool by name, or None if not found."""
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, str]]:
        """Return metadata for all registered tools."""
        return [
            {"name": t.name, "description": t.description}
            for t in self._tools.values()
        ]

    @property
    def tool_names(self) -> List[str]:
        """Return names of all registered tools."""
        return list(self._tools.keys())

    def register_defaults(self) -> None:
        """Register all built-in tools."""
        for tool_cls in [
            RAGTool,
            SummarizeTool,
            CompareTool,
            GreetingTool,
            ClarificationTool,
            OutOfScopeTool,
        ]:
            self.register(tool_cls())
        logger.info("All default tools registered (%d total)", len(self._tools))
