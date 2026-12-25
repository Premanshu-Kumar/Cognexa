"""
Answer Generation Module  (Phase 2)
===================================
Integrates an LLM to generate context-aware, grounded answers from
retrieved document chunks.

Supports:
  • OpenAI (gpt-3.5-turbo, gpt-4o-mini, …)  — primary
  • Groq   (openai/gpt-oss-120b, …)         — fast & free-tier friendly
  • Offline / stub mode when no API key is present

Features:
  • Anti-hallucination system prompt
  • Source-aware context injection
  • Configurable temperature / max_tokens
  • Graceful fallbacks
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Told what happens while an answer is made, for showing it as it is written:
#   {"type": "status", "status": "writing" | "rewriting" | "checking"}
#   {"type": "text", "text": "..."}    the next piece of the current draft
OnEvent = Callable[[Dict[str, Any]], None]

# ── Prompt templates ─────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful, accurate domain-specific AI assistant.
Your answers MUST be grounded strictly in the provided context documents.

Rules:
1. Use ONLY the information present in the CONTEXT section below.
2. If the context does not contain enough information to answer the question,
   reply with: "I don't have enough information in the knowledge base to answer that question."
3. Do NOT invent facts, numbers, or details that are not in the context.
4. When possible, quote or paraphrase the relevant parts of the context.
5. Keep answers clear, concise, and professional.
6. At the end of your answer, do NOT list sources yourself — the system will attach them.
"""

USER_PROMPT_TEMPLATE = """CONTEXT:
{context}

---

QUESTION: {question}

Answer the question using only the context above. If the context is insufficient, say so clearly."""

RETRY_PROMPT = """A check found these problems in your answer:
{problems}

Answer the question again using only the context. Leave out anything the context does not state, and do not mention this check. If nothing useful remains, reply with: "I don't have enough information in the knowledge base to answer that question.\""""


def is_refusal(answer: str) -> bool:
    """True if an answer says the knowledge base doesn't cover the question."""
    return "have enough information" in answer.lower()


GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"


def completion_options(model: str, max_tokens: int) -> Dict[str, Any]:
    """
    Token limit for a request, with room to think for gpt-oss models.

    Their reasoning counts towards the limit, so a small one could be used up
    before the answer starts.
    """
    if "gpt-oss" in model:
        return {"max_tokens": max_tokens + 500, "reasoning_effort": "low"}
    return {"max_tokens": max_tokens}


class Generator:
    """
    Generates grounded answers using retrieved context + an LLM.

    Provider selection (priority order):
        1. Explicit ``provider`` argument
        2. Environment / settings (OPENAI_API_KEY → openai, GROQ_API_KEY → groq)
        3. Stub mode (no API key)
    """

    SUPPORTED_PROVIDERS = {"openai", "groq", "stub"}

    def __init__(
        self,
        model_name: str = "gpt-3.5-turbo",
        api_key: str = "",
        provider: str = "auto",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        groq_api_key: str = "",
    ):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Resolve provider
        if provider == "auto":
            if self.api_key:
                self.provider = "openai"
            elif self.groq_api_key:
                self.provider = "groq"
            else:
                self.provider = "stub"
        else:
            self.provider = provider.lower()
            if self.provider not in self.SUPPORTED_PROVIDERS:
                raise ValueError(
                    f"Unsupported provider '{provider}'. "
                    f"Choose from {self.SUPPORTED_PROVIDERS}"
                )

        # Sensible default for Groq if user left the OpenAI default
        if self.provider == "groq" and self.model_name in (
            "gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o"
        ):
            self.model_name = GROQ_DEFAULT_MODEL

        self._client = None
        self._init_client()

        logger.info(
            "Generator ready — provider=%s  model=%s",
            self.provider,
            self.model_name,
        )

    # ── Client initialisation ────────────────────────────────

    def _init_client(self) -> None:
        if self.provider == "openai":
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                logger.error("openai package not installed — falling back to stub")
                self.provider = "stub"
            except Exception as exc:
                logger.error("Failed to init OpenAI client: %s — stub mode", exc)
                self.provider = "stub"

        elif self.provider == "groq":
            try:
                from openai import OpenAI  # Groq is OpenAI-compatible
                self._client = OpenAI(
                    api_key=self.groq_api_key,
                    base_url="https://api.groq.com/openai/v1",
                )
            except ImportError:
                logger.error("openai package not installed — falling back to stub")
                self.provider = "stub"
            except Exception as exc:
                logger.error("Failed to init Groq client: %s — stub mode", exc)
                self.provider = "stub"

    # ── Public API ───────────────────────────────────────────

    def generate(
        self,
        query: str,
        context: str,
        sources: List[str],
        *,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        rejected_answer: str = "",
        problems: Optional[List[str]] = None,
        on_event: Optional[OnEvent] = None,
    ) -> Dict[str, Any]:
        """
        Generate an answer for *query* grounded in *context*.

        Args:
            query:                User's question.
            context:              Concatenated relevant text chunks.
            sources:              List of source document names.
            conversation_history: Optional list of prior turns
                                  [{"role": "user"|"assistant", "content": "..."}].
            rejected_answer:      Earlier answer to correct, if this is a retry.
            problems:             What was wrong with it.
            on_event:             Gets the text piece by piece, if given.

        Returns:
            Dict with keys:
                answer, sources, model, provider, tokens_used (if available)
        """
        if not context or not context.strip():
            return {
                "answer": (
                    "I don't have enough information in my knowledge base to "
                    "answer that question. Please upload relevant documents first."
                ),
                "sources": [],
                "model": self.model_name,
                "provider": self.provider,
                "tokens_used": None,
            }

        if self.provider == "stub":
            return self._stub_generate(query, context, sources)

        return self._llm_generate(
            query, context, sources, conversation_history, rejected_answer, problems,
            on_event,
        )

    # ── LLM call ─────────────────────────────────────────────

    def _llm_generate(
        self,
        query: str,
        context: str,
        sources: List[str],
        conversation_history: Optional[List[Dict[str, str]]] = None,
        rejected_answer: str = "",
        problems: Optional[List[str]] = None,
        on_event: Optional[OnEvent] = None,
    ) -> Dict[str, Any]:
        user_content = USER_PROMPT_TEMPLATE.format(
            context=context.strip(),
            question=query.strip(),
        )

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

        # Optional short conversation history (last 4 turns)
        if conversation_history:
            for turn in conversation_history[-4:]:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_content})
        if rejected_answer:
            listed = "\n".join(f"- {problem}" for problem in problems or [])
            messages.append({"role": "assistant", "content": rejected_answer})
            messages.append(
                {"role": "user", "content": RETRY_PROMPT.format(problems=listed)}
            )

        try:
            request = {
                "model": self.model_name,
                "messages": messages,
                "temperature": self.temperature,
                **completion_options(self.model_name, self.max_tokens),
            }
            if on_event:
                on_event({
                    "type": "status",
                    "status": "rewriting" if rejected_answer else "writing",
                })
                answer, tokens = self._stream(request, on_event)
            else:
                response = self._client.chat.completions.create(**request)
                answer = response.choices[0].message.content.strip()
                tokens = getattr(response.usage, "total_tokens", None)

            logger.info(
                "LLM answer generated (provider=%s, tokens=%s)",
                self.provider,
                tokens,
            )
            return {
                "answer": answer,
                "sources": sources,
                "model": self.model_name,
                "provider": self.provider,
                "tokens_used": tokens,
            }

        except Exception as exc:
            logger.exception("LLM generation failed — returning graceful error")
            return {
                "answer": (
                    "Sorry, I encountered an error while generating the answer. "
                    f"Please try again later. (Details: {type(exc).__name__})"
                ),
                "sources": sources,
                "model": self.model_name,
                "provider": self.provider,
                "tokens_used": None,
                "error": str(exc),
            }

    def _stream(
        self, request: Dict[str, Any], on_event: OnEvent
    ) -> Tuple[str, Optional[int]]:
        """Pass on the text as it arrives. Returns all of it and the tokens used."""
        parts: List[str] = []
        tokens = None
        with self._client.chat.completions.create(
            **request, stream=True, stream_options={"include_usage": True}
        ) as chunks:
            for chunk in chunks:
                if chunk.usage:
                    tokens = chunk.usage.total_tokens
                # The last chunk has no choices, and those with reasoning no content
                text = chunk.choices[0].delta.content if chunk.choices else None
                if text:
                    parts.append(text)
                    on_event({"type": "text", "text": text})
        return "".join(parts).strip(), tokens

    # ── Stub (no API key) ────────────────────────────────────

    def _stub_generate(
        self,
        query: str,
        context: str,
        sources: List[str],
    ) -> Dict[str, Any]:
        """
        Deterministic offline response used when no LLM API key is configured.
        Still returns the retrieved context so the API is useful for testing.
        """
        logger.info("generate() — stub mode (no LLM API key)")
        preview = context[:800] + ("…" if len(context) > 800 else "")
        answer = (
            "[Stub mode — set OPENAI_API_KEY or GROQ_API_KEY for real answers]\n\n"
            f"Question: {query}\n\n"
            f"Retrieved context from {len(sources)} source(s):\n\n"
            f"---\n{preview}\n---"
        )
        return {
            "answer": answer,
            "sources": sources,
            "model": "stub",
            "provider": "stub",
            "tokens_used": None,
        }
