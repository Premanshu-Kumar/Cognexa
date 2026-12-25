"""
Query Router  (Phase 3)
========================
Maps detected intents to the appropriate tool from the ToolRegistry.

The router is a configurable lookup table that the JEV orchestrator
consults after intent detection to decide which tool to execute.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .intent import Intent
from .tools import BaseTool, ToolRegistry

logger = logging.getLogger(__name__)


# ── Default intent → tool mapping ────────────────────────────

_DEFAULT_ROUTING_TABLE: Dict[Intent, str] = {
    Intent.RAG_QUERY:     "rag_query",
    Intent.GREETING:      "greeting",
    Intent.CLARIFICATION: "clarification",
    Intent.OUT_OF_SCOPE:  "out_of_scope",
    Intent.SUMMARIZE:     "summarize",
    Intent.COMPARE:       "compare",
}


class QueryRouter:
    """
    Routes intents to tools.

    The routing table can be customized at init time or by calling
    :meth:`set_route` after construction.

    Usage::

        router = QueryRouter(registry)
        tool = router.route(Intent.RAG_QUERY)
        # → RAGTool instance

        # Override a route
        router.set_route(Intent.SUMMARIZE, "rag_query")
    """

    def __init__(
        self,
        registry: ToolRegistry,
        routing_table: Optional[Dict[Intent, str]] = None,
    ) -> None:
        """
        Args:
            registry:      ToolRegistry containing registered tools.
            routing_table: Custom intent → tool-name mapping.
                           Defaults to the built-in routing table.
        """
        self._registry = registry
        self._table: Dict[Intent, str] = dict(
            routing_table or _DEFAULT_ROUTING_TABLE
        )

        logger.info(
            "QueryRouter ready — %d routes configured",
            len(self._table),
        )

    # ── Public API ───────────────────────────────────────────

    def route(self, intent: Intent) -> Optional[BaseTool]:
        """
        Look up the tool for a given intent.

        Args:
            intent: The classified intent.

        Returns:
            The matching BaseTool instance, or None if no route / tool found.
        """
        tool_name = self._table.get(intent)
        if tool_name is None:
            logger.warning("No route defined for intent: %s", intent.value)
            return None

        tool = self._registry.get(tool_name)
        if tool is None:
            logger.warning(
                "Route maps intent '%s' to tool '%s', but tool not found in registry",
                intent.value,
                tool_name,
            )
            return None

        logger.info("Routed intent '%s' → tool '%s'", intent.value, tool_name)
        return tool

    # ── Configuration ────────────────────────────────────────

    def set_route(self, intent: Intent, tool_name: str) -> None:
        """Override the route for a specific intent."""
        self._table[intent] = tool_name
        logger.info("Route updated: %s → %s", intent.value, tool_name)

    def get_routing_table(self) -> Dict[str, str]:
        """Return the current routing table as a JSON-serializable dict."""
        return {k.value: v for k, v in self._table.items()}

    @property
    def fallback_tool_name(self) -> str:
        """The tool used when no route matches (defaults to rag_query)."""
        return self._table.get(Intent.RAG_QUERY, "rag_query")
