"""
Intent Detection Module  (Phase 3)
====================================
Classifies user queries into actionable intents that the JEV orchestrator
uses to route queries to the appropriate tool.

Supports two classification modes:
  • **Heuristic** — fast keyword/pattern matching (always available)
  • **LLM-based** — uses the configured LLM for nuanced classification
                     (requires API key; falls back to heuristic)

Intents:
    rag_query      — Standard knowledge-base Q&A
    greeting       — Hello / thanks / goodbye
    clarification  — Ambiguous or too-short query
    out_of_scope   — Off-topic or harmful queries
    summarize      — "Summarize document X" style requests
    compare        — "Compare A vs B" style requests
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from ..rag.generation import completion_options

logger = logging.getLogger(__name__)


# ── Intent enum ──────────────────────────────────────────────

class Intent(str, Enum):
    """Supported query intents."""
    RAG_QUERY = "rag_query"
    GREETING = "greeting"
    CLARIFICATION = "clarification"
    OUT_OF_SCOPE = "out_of_scope"
    SUMMARIZE = "summarize"
    COMPARE = "compare"


@dataclass
class IntentResult:
    """Result of intent classification."""
    intent: Intent
    confidence: float          # 0.0 – 1.0
    method: str                # "heuristic" | "llm"
    reasoning: str = ""        # brief explanation
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent.value,
            "confidence": round(self.confidence, 3),
            "method": self.method,
            "reasoning": self.reasoning,
            "metadata": self.metadata,
        }


# ── Pattern banks ────────────────────────────────────────────

# Openers are stripped from the front of a message, so that a real request
# after them ("Hi, how many leave days?") is classified on its own merits.
# The (?!-) guard keeps words like "Hi-tech" from counting as a greeting.
_HELLO_OPENER = re.compile(
    r"^\W*(hi|hello|hey|howdy|greetings|good\s*(morning|afternoon|evening))\b(?!-)"
    r"(\s+(there|all|everyone|team|again)\b)?",
    re.IGNORECASE,
)

# Also consumes what the thanks is for: "Thanks for the summary" is not a
# request to summarize.
_CLOSING_OPENER = re.compile(
    r"^\W*(thanks|thank\s*you|thx|cheers|bye|goodbye|see\s*you)\b(?!-)"
    r"(\s+(so\s+much|very\s+much|a\s+lot|again)\b)?"
    r"(\s+for\b[^,.;:!?]*)?",
    re.IGNORECASE,
)

_SMALL_TALK = re.compile(
    r"^\W*(what\'?s?\s*up|sup|yo|how\s+are\s+you(\s+doing)?(\s+today)?|"
    r"how\'?s\s+it\s+going|nice\s+to\s+meet\s+you)\W*$",
    re.IGNORECASE,
)

_SUMMARIZE_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(summarize|summarise|summary|give\s+me\s+a\s+summary|overview)\b",
        r"\b(tldr|tl\s*;\s*dr|brief|briefing)\b",
        r"\b(key\s+points|main\s+points|highlights)\b",
    ]
]

_COMPARE_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(compare|comparison|versus|vs\.?|differ(ence|ent|s)?)\b",
        r"\b(contrast|similarities?\s+and\s+differences?)\b",
        r"\bhow\s+(does|do|is|are)\s+.+\s+(differ|compare)\b",
    ]
]

_OUT_OF_SCOPE_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(write\s+me\s+(a\s+)?(\w+\s+)*(code|program|script|essay|poem|story))\b",
        r"\b(generate\s+(an?\s+)?(\w+\s+)*(image|picture|photo|video))\b",
        r"\b(translate\s+.+\s+(to|into)\s+\w+)\b",
        r"\b(play\s+(a\s+)?(game|music|song))\b",
    ]
]

# Live data the system has no access to. Skipped when the query mentions a
# document, since "the weather policy" is a knowledge-base question.
_LIVE_DATA_PATTERNS: List[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bwhat(\'?s|\s+is)\s+the\s+weather"
        r"(\s+(like|today|tonight|tomorrow|now|right\s+now|outside|forecast|"
        r"in|at|this|for\s+(today|tomorrow))\b|\W*$)",
        r"\b(stock\s+price|cryptocurrency)\b",
    ]
]

_DOCUMENT_TERMS = re.compile(
    r"\b(polic(y|ies)|handbook|manual|documents?|guidelines?|procedures?|"
    r"rules?|clauses?|sections?|contracts?|agreements?|reports?)\b",
    re.IGNORECASE,
)

_QUESTION_INDICATORS = re.compile(
    r"(^\W*(what|who|where|when|why|how|which|is|are|do|does|did|can|could|"
    r"will|would|shall|should|tell|explain|describe|define|list)\b|"
    r"\?\s*$)",
    re.IGNORECASE,
)


# ── LLM classification prompt ───────────────────────────────

_LLM_INTENT_PROMPT = """You are an intent classifier for a domain-specific Q&A system that answers questions from a private knowledge base of uploaded documents.

Classify the user's query into exactly ONE of these intents:
- rag_query: The user is asking a factual question that should be answered from the knowledge base.
- greeting: The user is saying hello, thanks, or goodbye — no retrieval needed.
- clarification: The query is too vague, ambiguous, or short (1-2 words with no clear meaning) to act on.
- out_of_scope: The user is asking for something the system cannot do (code generation, image creation, live data, etc.).
- summarize: The user wants a summary of a document or topic from the knowledge base.
- compare: The user wants to compare two or more things from the knowledge base.

Respond with ONLY a JSON object in this exact format (no markdown, no extra text):
{"intent": "<intent_name>", "confidence": <0.0-1.0>, "reasoning": "<brief explanation>"}

User query: "{query}"
"""


class IntentDetector:
    """
    Detects the intent behind a user query.

    Uses heuristic pattern matching by default. When an LLM client
    is provided, uses LLM-based classification for ambiguous queries
    and validates heuristic results.
    """

    # Minimum query length to be considered meaningful
    MIN_QUERY_LENGTH = 3

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        llm_model: str = "gpt-3.5-turbo",
        use_llm: bool = False,
    ):
        """
        Args:
            llm_client:  OpenAI-compatible client (optional).
            llm_model:   Model name for LLM classification.
            use_llm:     If True and llm_client is set, use LLM for
                         ambiguous queries.
        """
        self._client = llm_client
        self._model = llm_model
        self._use_llm = use_llm and llm_client is not None

        logger.info(
            "IntentDetector ready (llm=%s, model=%s)",
            "enabled" if self._use_llm else "heuristic-only",
            self._model if self._use_llm else "n/a",
        )

    # ── Public API ───────────────────────────────────────────

    def detect(
        self,
        query: str,
        *,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> IntentResult:
        """
        Classify a user query into an intent.

        Args:
            query:                The user's raw query string.
            conversation_history: Optional prior turns for context.

        Returns:
            IntentResult with intent, confidence, and reasoning.
        """
        if not query or not query.strip():
            return IntentResult(
                intent=Intent.CLARIFICATION,
                confidence=1.0,
                method="heuristic",
                reasoning="Empty query",
            )

        cleaned = query.strip()

        # Too short to be meaningful
        if len(cleaned) < self.MIN_QUERY_LENGTH:
            return IntentResult(
                intent=Intent.CLARIFICATION,
                confidence=0.9,
                method="heuristic",
                reasoning=f"Query too short ({len(cleaned)} chars)",
            )

        # Try heuristic detection first
        heuristic = self._heuristic_detect(cleaned)

        # If heuristic is confident enough, return it directly
        if heuristic.confidence >= 0.8:
            logger.info(
                "Intent: %s (conf=%.2f, method=heuristic) for: '%.60s…'",
                heuristic.intent.value,
                heuristic.confidence,
                cleaned,
            )
            return heuristic

        # If LLM is available and heuristic is uncertain, escalate
        if self._use_llm:
            llm_result = self._llm_detect(cleaned)
            if llm_result is not None:
                logger.info(
                    "Intent: %s (conf=%.2f, method=llm) for: '%.60s…'",
                    llm_result.intent.value,
                    llm_result.confidence,
                    cleaned,
                )
                return llm_result

        # Fall back to heuristic result
        logger.info(
            "Intent: %s (conf=%.2f, method=heuristic/fallback) for: '%.60s…'",
            heuristic.intent.value,
            heuristic.confidence,
            cleaned,
        )
        return heuristic

    # ── Heuristic detection ──────────────────────────────────

    def _heuristic_detect(self, query: str) -> IntentResult:
        """Pattern-based intent classification."""

        greeting = IntentResult(
            intent=Intent.GREETING,
            confidence=0.95,
            method="heuristic",
            reasoning="Matched greeting pattern",
        )

        if _SMALL_TALK.search(query):
            return greeting

        hello = _HELLO_OPENER.match(query)
        opener = hello or _CLOSING_OPENER.match(query)
        if opener is None:
            return self._classify_request(query)

        # Classify whatever follows the opener
        rest = query[opener.end():].strip(" \t\r\n,.;:!-")
        if not re.search(r"\w", rest) or _SMALL_TALK.search(rest):
            return greeting

        result = self._classify_request(rest)
        if result.confidence < 0.8:
            # No clear request. "Hi John" and "Thanks, that helped" are
            # greetings; "Hello, leave policy" is a terse question.
            if hello is None or len(rest.split()) == 1:
                return greeting
        return result

    def _classify_request(self, query: str) -> IntentResult:
        """Classify a query that has had any greeting removed."""

        # Check summarize patterns
        for pat in _SUMMARIZE_PATTERNS:
            if pat.search(query):
                return IntentResult(
                    intent=Intent.SUMMARIZE,
                    confidence=0.85,
                    method="heuristic",
                    reasoning="Matched summarize pattern",
                )

        # Check compare patterns
        for pat in _COMPARE_PATTERNS:
            if pat.search(query):
                return IntentResult(
                    intent=Intent.COMPARE,
                    confidence=0.85,
                    method="heuristic",
                    reasoning="Matched compare pattern",
                )

        # Check out-of-scope patterns
        for pat in _OUT_OF_SCOPE_PATTERNS:
            if pat.search(query):
                return IntentResult(
                    intent=Intent.OUT_OF_SCOPE,
                    confidence=0.80,
                    method="heuristic",
                    reasoning="Matched out-of-scope pattern",
                )

        if not _DOCUMENT_TERMS.search(query):
            for pat in _LIVE_DATA_PATTERNS:
                if pat.search(query):
                    return IntentResult(
                        intent=Intent.OUT_OF_SCOPE,
                        confidence=0.80,
                        method="heuristic",
                        reasoning="Matched live-data pattern",
                    )

        # Check if it looks like a question (has question words or punctuation)
        if _QUESTION_INDICATORS.search(query):
            return IntentResult(
                intent=Intent.RAG_QUERY,
                confidence=0.85,
                method="heuristic",
                reasoning="Query contains question indicators",
            )

        # Default: treat as RAG query with moderate confidence
        return IntentResult(
            intent=Intent.RAG_QUERY,
            confidence=0.6,
            method="heuristic",
            reasoning="Default — treating as knowledge-base query",
        )

    # ── LLM-based detection ──────────────────────────────────

    def _llm_detect(self, query: str) -> Optional[IntentResult]:
        """Use the LLM for more nuanced intent classification."""
        import json

        try:
            # Not str.format(): the prompt contains literal JSON braces
            prompt = _LLM_INTENT_PROMPT.replace("{query}", query)
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                **completion_options(self._model, 150),
            )

            raw = response.choices[0].message.content.strip()
            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = re.sub(r"^```\w*\n?", "", raw)
                raw = re.sub(r"\n?```$", "", raw)

            data = json.loads(raw)
            intent_str = data.get("intent", "rag_query")
            confidence = float(data.get("confidence", 0.7))
            reasoning = data.get("reasoning", "LLM classification")

            # Validate the intent is known
            try:
                intent = Intent(intent_str)
            except ValueError:
                logger.warning("LLM returned unknown intent: %s", intent_str)
                return None

            return IntentResult(
                intent=intent,
                confidence=min(confidence, 1.0),
                method="llm",
                reasoning=reasoning,
            )

        except Exception as exc:
            logger.warning("LLM intent detection failed: %s — using heuristic", exc)
            return None
