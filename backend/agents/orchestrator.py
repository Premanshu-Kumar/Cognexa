"""
JEV Orchestrator  (Phase 3)
=============================
The main brain of the agentic RAG system.

Implements the **Judge → Execute → Verify** pattern:

    1. **Judge**   — Detect the user's intent via IntentDetector
    2. **Execute** — Route to the appropriate tool and run it
    3. **Verify**  — Check the answer against its sources; retry once if
                     something is unsupported, then decline to answer

The orchestrator keeps a separate AgentMemory per chat session and
coordinates all Phase 3 components (IntentDetector, ToolRegistry, QueryRouter).

Usage::

    orchestrator = JEVOrchestrator(pipeline=pipeline)
    result = orchestrator.orchestrate("How many leave days?")
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from .intent import Intent, IntentDetector, IntentResult
from .memory import AgentMemory
from .router import QueryRouter
from .tools import ToolRegistry
from .verifier import AnswerVerifier, Verification
from ..rag.generation import OnEvent, is_refusal

logger = logging.getLogger(__name__)

_UNVERIFIED_ANSWER = (
    "I don't have enough information in the knowledge base to answer that "
    "reliably. I found related passages, but couldn't confirm an answer from "
    "them. Please check the cited documents directly."
)


def _skipped(reason: str) -> Dict[str, Any]:
    return {"status": "skipped", "reason": reason}


class JEVOrchestrator:
    """
    Judge → Execute → Verify orchestration engine.

    Coordinates intent detection, tool routing, execution, and
    response verification for every user query.
    """

    def __init__(
        self,
        pipeline: Any,
        *,
        llm_client: Optional[Any] = None,
        llm_model: str = "gpt-3.5-turbo",
        use_llm_intent: bool = False,
        max_memory_turns: int = 20,
        max_sessions: int = 1000,
        verify: bool = True,
        verify_with_llm: bool = True,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> None:
        """
        Args:
            pipeline:          The IndexingPipeline instance from Phase 2.
            llm_client:        Optional OpenAI-compatible client for LLM intent.
            llm_model:         Model name for LLM intent detection.
            use_llm_intent:    Whether to use LLM for ambiguous intent detection.
            max_memory_turns:  Max conversation turns to keep per session.
            max_sessions:      Max sessions to keep; the least recently used
                               is dropped first.
            verify:            Whether to check answers against their sources.
            verify_with_llm:   Also check with the LLM (at least one more
                               request per answer), not only the figures.
            top_k:             Default number of chunks to retrieve.
            min_similarity:    Default minimum similarity threshold.
        """
        self._pipeline = pipeline
        self._top_k = top_k
        self._min_similarity = min_similarity

        # ── Initialize components ────────────────────────────
        self._intent_detector = IntentDetector(
            llm_client=llm_client,
            llm_model=llm_model,
            use_llm=use_llm_intent,
        )

        self._registry = ToolRegistry()
        self._registry.register_defaults()

        self._router = QueryRouter(self._registry)

        self._verifier: Optional[AnswerVerifier] = None
        if verify:
            generator = getattr(pipeline, "generator", None)
            self._verifier = AnswerVerifier(
                llm_client=getattr(generator, "_client", None) if verify_with_llm else None,
                llm_model=getattr(generator, "model_name", ""),
            )

        # Activity across all sessions, for statistics only. Never used as
        # conversation history: that would leak one user's chat to another.
        self._memory = AgentMemory(max_turns=max_memory_turns)

        self._max_memory_turns = max_memory_turns
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, AgentMemory] = OrderedDict()
        self._sessions_lock = threading.Lock()

        logger.info(
            "JEVOrchestrator ready — tools=%s, llm_intent=%s",
            self._registry.tool_names,
            use_llm_intent,
        )

    # ── Public API ───────────────────────────────────────────

    def orchestrate(
        self,
        question: str,
        *,
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        session_id: Optional[str] = None,
        on_event: Optional[OnEvent] = None,
    ) -> Dict[str, Any]:
        """
        Process a user query through the Judge → Execute → Verify pipeline.

        Args:
            question:             The user's natural-language query.
            top_k:                Override default chunk count.
            min_similarity:       Override default similarity threshold.
            conversation_history: Optional external conversation history
                                  (takes priority over session memory).
            session_id:           Chat session whose memory to use. Without
                                  one, no earlier turns are recalled.
            on_event:             Gets each draft piece by piece, and is told
                                  when it is checked. A draft can still be
                                  rejected: only the returned answer counts.

        Returns:
            Dict containing: answer, sources, intent, tool_used,
            model, provider, tokens_used, jev_metadata, success.
        """
        start_time = time.time()

        if not question or not question.strip():
            return self._build_response(
                success=False,
                answer="",
                error="Question cannot be empty",
                intent_result=IntentResult(
                    intent=Intent.CLARIFICATION,
                    confidence=1.0,
                    method="validation",
                    reasoning="Empty input",
                ),
                elapsed=0.0,
            )

        question = question.strip()
        k = top_k if top_k is not None else self._top_k
        sim = min_similarity if min_similarity is not None else self._min_similarity

        # Use external history, or this session's own memory
        session = self._get_session(session_id) if session_id else None
        merged_history = self._merge_history(conversation_history, session)

        # ──────────────────────────────────────────────────────
        # 1. JUDGE — Detect intent
        # ──────────────────────────────────────────────────────
        intent_result = self._judge(question, merged_history)

        # ──────────────────────────────────────────────────────
        # 2. EXECUTE — Route to tool and run
        # ──────────────────────────────────────────────────────
        tool_result = self._execute(
            question=question,
            intent_result=intent_result,
            conversation_history=merged_history,
            top_k=k,
            min_similarity=sim,
            on_event=on_event,
        )

        # ──────────────────────────────────────────────────────
        # 3. VERIFY — Validate response quality
        # ──────────────────────────────────────────────────────
        verified_result = self._verify(question, tool_result, merged_history, on_event)

        # ── Update memory ────────────────────────────────────
        for memory in (self._memory, session):
            if memory is None:
                continue
            memory.add_user_turn(
                question,
                intent=intent_result.intent.value,
            )
            memory.add_assistant_turn(
                verified_result.get("answer", ""),
                tool_used=verified_result.get("tool_used"),
            )

        elapsed = time.time() - start_time

        response = self._build_response(
            success=verified_result.get("success", True),
            answer=verified_result.get("answer", ""),
            sources=verified_result.get("sources", []),
            results=verified_result.get("results", []),
            result_count=verified_result.get("result_count", 0),
            model=verified_result.get("model"),
            provider=verified_result.get("provider"),
            tokens_used=verified_result.get("tokens_used"),
            intent_result=intent_result,
            tool_used=verified_result.get("tool_used"),
            verification=verified_result.get("verification"),
            elapsed=elapsed,
            error=verified_result.get("error"),
        )

        logger.info(
            "Orchestration complete — intent=%s, tool=%s, elapsed=%.3fs",
            intent_result.intent.value,
            verified_result.get("tool_used", "?"),
            elapsed,
        )

        return response

    # ── Judge ─────────────────────────────────────────────────

    def _judge(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]],
    ) -> IntentResult:
        """Phase 1: Detect intent."""
        return self._intent_detector.detect(
            question,
            conversation_history=history,
        )

    # ── Execute ──────────────────────────────────────────────

    def _execute(
        self,
        question: str,
        intent_result: IntentResult,
        conversation_history: Optional[List[Dict[str, str]]],
        top_k: int,
        min_similarity: float,
        on_event: Optional[OnEvent] = None,
    ) -> Dict[str, Any]:
        """Phase 2: Route to tool and execute."""

        tool = self._router.route(intent_result.intent)

        # Fallback to RAG if routing fails
        if tool is None:
            logger.warning(
                "No tool for intent '%s' — falling back to rag_query",
                intent_result.intent.value,
            )
            tool = self._registry.get("rag_query")
            if tool is None:
                return {
                    "success": False,
                    "answer": "Internal error: no tools available.",
                    "sources": [],
                    "tool_used": None,
                }

        try:
            result = tool.execute(
                question,
                pipeline=self._pipeline,
                conversation_history=conversation_history,
                top_k=top_k,
                min_similarity=min_similarity,
                on_event=on_event,
            )
            return result

        except Exception as exc:
            logger.exception("Tool execution failed: %s", tool.name)
            return {
                "success": False,
                "answer": (
                    "Sorry, I encountered an error while processing your request. "
                    f"(Tool: {tool.name}, Error: {type(exc).__name__})"
                ),
                "sources": [],
                "tool_used": tool.name,
                "error": str(exc),
            }

    # ── Verify ───────────────────────────────────────────────

    def _verify(
        self,
        question: str,
        tool_result: Dict[str, Any],
        history: Optional[List[Dict[str, str]]],
        on_event: Optional[OnEvent] = None,
    ) -> Dict[str, Any]:
        """
        Phase 3: Check the answer against its sources.

        Sets ``verification`` on the result, with a ``status`` of:
            passed    – nothing unsupported was found
            corrected – the first answer had problems; the second passed
            rejected  – both had problems, so the user gets no answer
            skipped   – nothing to check (see ``reason``)
        """
        answer = tool_result.get("answer", "")
        if not answer or not answer.strip():
            logger.warning("Verification: empty answer — injecting fallback")
            tool_result["answer"] = (
                "I wasn't able to generate a response for your question. "
                "Please try rephrasing or ask a different question."
            )
            tool_result["verification"] = _skipped("empty answer")
            return tool_result

        if self._verifier is None:
            tool_result["verification"] = _skipped("disabled")
        elif tool_result.get("error"):
            tool_result["verification"] = _skipped("generation failed")
        elif not tool_result.get("context"):
            tool_result["verification"] = _skipped("no sources used")
        elif tool_result.get("provider") == "stub":
            tool_result["verification"] = _skipped("stub mode")
        elif is_refusal(answer):
            tool_result["verification"] = _skipped("no answer given")
        else:
            self._check_answer(question, tool_result, history, on_event)
        return tool_result

    def _check_answer(
        self,
        question: str,
        tool_result: Dict[str, Any],
        history: Optional[List[Dict[str, str]]],
        on_event: Optional[OnEvent] = None,
    ) -> None:
        """Verify a generated answer, correcting or replacing it if needed."""
        def check(answer: str) -> Verification:
            if on_event:
                on_event({"type": "status", "status": "checking"})
            return self._verifier.verify(question, answer, context, asked)

        context = tool_result["context"]
        asked = "\n".join(
            turn["content"] for turn in history or [] if turn.get("role") == "user"
        )
        tokens = tool_result.get("tokens_used") or 0

        first = check(tool_result["answer"])
        tokens += first.tokens_used
        status, checks = "passed", first.checks

        if not first.passed:
            logger.info("Verification found problems: %s", first.problems)
            retry = self._pipeline.generator.generate(
                query=tool_result.get("generation_query") or question,
                context=context,
                sources=tool_result.get("sources", []),
                conversation_history=history,
                rejected_answer=tool_result["answer"],
                problems=first.problems,
                on_event=on_event,
            )
            tokens += retry.get("tokens_used") or 0
            answer = retry.get("answer", "").strip()

            status, checks = "rejected", first.checks
            if is_refusal(answer):
                tool_result["answer"] = answer
            else:
                tool_result["answer"] = _UNVERIFIED_ANSWER
                if answer and not retry.get("error"):
                    second = check(answer)
                    tokens += second.tokens_used
                    checks = second.checks
                    if second.passed:
                        status = "corrected"
                        tool_result["answer"] = answer

        tool_result["tokens_used"] = tokens or None
        tool_result["verification"] = {
            "status": status,
            "checks": checks,
            "problems": first.problems,
        }

    # ── Sessions & history ───────────────────────────────────

    def _get_session(self, session_id: str) -> AgentMemory:
        """Return the session's memory, creating it if needed."""
        with self._sessions_lock:
            memory = self._sessions.get(session_id)
            if memory is None:
                memory = AgentMemory(max_turns=self._max_memory_turns)
                self._sessions[session_id] = memory
                while len(self._sessions) > self._max_sessions:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session_id)
            return memory

    def forget_session(self, session_id: str) -> None:
        """Drop everything remembered about a session."""
        with self._sessions_lock:
            self._sessions.pop(session_id, None)

    def _merge_history(
        self,
        external_history: Optional[List[Dict[str, str]]],
        session: Optional[AgentMemory],
    ) -> Optional[List[Dict[str, str]]]:
        """
        Pick the conversation history for this query.

        Priority: external history (if provided), then session memory.
        """
        if external_history:
            return external_history

        if session is not None and not session.is_empty:
            return session.get_chat_history(last_n=8)

        return None

    # ── Response building ────────────────────────────────────

    def _build_response(
        self,
        *,
        success: bool,
        answer: str,
        intent_result: IntentResult,
        elapsed: float,
        sources: Optional[list] = None,
        results: Optional[list] = None,
        result_count: int = 0,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        tokens_used: Optional[int] = None,
        tool_used: Optional[str] = None,
        error: Optional[str] = None,
        verification: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Assemble the final response dict."""
        response: Dict[str, Any] = {
            "success": success,
            "question": answer if not success else None,
            "answer": answer,
            "sources": sources or [],
            "result_count": result_count,
            "model": model,
            "provider": provider,
            "tokens_used": tokens_used,
            # JEV-specific metadata
            "jev": {
                "intent": intent_result.intent.value,
                "intent_confidence": intent_result.confidence,
                "intent_method": intent_result.method,
                "intent_reasoning": intent_result.reasoning,
                "tool_used": tool_used or intent_result.intent.value,
                "verification": verification,
                "orchestration_time_ms": round(elapsed * 1000, 1),
            },
        }

        if results:
            response["results"] = results

        if error:
            response["error"] = error

        return response

    # ── Accessors ────────────────────────────────────────────

    @property
    def memory(self) -> AgentMemory:
        """Activity across all sessions (for stats, not chat history)."""
        return self._memory

    @property
    def registry(self) -> ToolRegistry:
        """Access the tool registry."""
        return self._registry

    @property
    def router(self) -> QueryRouter:
        """Access the query router."""
        return self._router

    def get_status(self) -> Dict[str, Any]:
        """Return orchestrator status and statistics."""
        return {
            "orchestrator": "JEV",
            "version": "0.3.0",
            "tools": self._registry.list_tools(),
            "routing_table": self._router.get_routing_table(),
            "memory_stats": {
                **self._memory.get_stats(),
                "active_sessions": len(self._sessions),
            },
        }
