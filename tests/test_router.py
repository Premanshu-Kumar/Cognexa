"""
Phase 3 — Query Router Tests
==============================
Tests for intent-to-tool routing.

Run:
    pytest tests/test_router.py -v
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.intent import Intent
from backend.agents.router import QueryRouter
from backend.agents.tools import ToolRegistry


@pytest.fixture
def registry():
    reg = ToolRegistry()
    reg.register_defaults()
    return reg


@pytest.fixture
def router(registry):
    return QueryRouter(registry)


# ═══════════════════════════════════════════════════════════
# Routing
# ═══════════════════════════════════════════════════════════

class TestRouting:
    @pytest.mark.parametrize("intent,expected_tool", [
        (Intent.RAG_QUERY, "rag_query"),
        (Intent.GREETING, "greeting"),
        (Intent.CLARIFICATION, "clarification"),
        (Intent.OUT_OF_SCOPE, "out_of_scope"),
        (Intent.SUMMARIZE, "summarize"),
        (Intent.COMPARE, "compare"),
    ])
    def test_default_routing(self, router, intent, expected_tool):
        tool = router.route(intent)
        assert tool is not None
        assert tool.name == expected_tool

    def test_route_override(self, router):
        """Override summarize to use rag_query tool instead."""
        router.set_route(Intent.SUMMARIZE, "rag_query")
        tool = router.route(Intent.SUMMARIZE)
        assert tool.name == "rag_query"

    def test_get_routing_table(self, router):
        table = router.get_routing_table()
        assert isinstance(table, dict)
        assert "rag_query" in table
        assert table["rag_query"] == "rag_query"
        assert table["greeting"] == "greeting"

    def test_route_with_missing_tool_returns_none(self, registry):
        """If a route points to a non-existent tool, return None."""
        router = QueryRouter(registry)
        router.set_route(Intent.RAG_QUERY, "nonexistent_tool")
        tool = router.route(Intent.RAG_QUERY)
        assert tool is None

    def test_fallback_tool_name(self, router):
        assert router.fallback_tool_name == "rag_query"
