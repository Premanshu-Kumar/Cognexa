"""
Phase 3 — Tool Registry \u0026 Execution Tests
==========================================
Tests for all built-in tools and the ToolRegistry.

Run:
    pytest tests/test_tools.py -v
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.agents.tools import (
    BaseTool,
    ClarificationTool,
    CompareTool,
    GreetingTool,
    OutOfScopeTool,
    RAGTool,
    SummarizeTool,
    ToolRegistry,
)


# ═══════════════════════════════════════════════════════════
# ToolRegistry
# ═══════════════════════════════════════════════════════════

class TestToolRegistry:
    def test_register_and_get(self):
        reg = ToolRegistry()
        tool = GreetingTool()
        reg.register(tool)
        assert reg.get("greeting") is tool

    def test_get_unknown_returns_none(self):
        reg = ToolRegistry()
        assert reg.get("nonexistent") is None

    def test_register_defaults(self):
        reg = ToolRegistry()
        reg.register_defaults()
        assert len(reg.tool_names) == 6
        assert "rag_query" in reg.tool_names
        assert "greeting" in reg.tool_names
        assert "clarification" in reg.tool_names
        assert "out_of_scope" in reg.tool_names
        assert "summarize" in reg.tool_names
        assert "compare" in reg.tool_names

    def test_list_tools(self):
        reg = ToolRegistry()
        reg.register_defaults()
        tools = reg.list_tools()
        assert len(tools) == 6
        names = [t["name"] for t in tools]
        assert "rag_query" in names


# ═══════════════════════════════════════════════════════════
# GreetingTool
# ═══════════════════════════════════════════════════════════

class TestGreetingTool:
    def test_greeting_response(self):
        tool = GreetingTool()
        result = tool.execute("Hello!")
        assert result["success"] is True
        assert result["tool_used"] == "greeting"
        assert result["answer"]  # non-empty
        assert result["sources"] == []
        assert result["provider"] == "system"

    def test_thanks_response(self):
        tool = GreetingTool()
        result = tool.execute("Thank you!")
        assert "welcome" in result["answer"].lower() or "happy" in result["answer"].lower() or "glad" in result["answer"].lower()

    def test_goodbye_response(self):
        tool = GreetingTool()
        result = tool.execute("Goodbye!")
        assert any(w in result["answer"].lower() for w in ("bye", "see you", "great day"))


# ═══════════════════════════════════════════════════════════
# ClarificationTool
# ═══════════════════════════════════════════════════════════

class TestClarificationTool:
    def test_clarification_response(self):
        tool = ClarificationTool()
        result = tool.execute("hm")
        assert result["success"] is True
        assert result["tool_used"] == "clarification"
        assert "more detail" in result["answer"].lower() or "specific question" in result["answer"].lower()
        assert result["sources"] == []


# ═══════════════════════════════════════════════════════════
# OutOfScopeTool
# ═══════════════════════════════════════════════════════════

class TestOutOfScopeTool:
    def test_out_of_scope_response(self):
        tool = OutOfScopeTool()
        result = tool.execute("Write me a poem")
        assert result["success"] is True
        assert result["tool_used"] == "out_of_scope"
        assert "can't help" in result["answer"].lower() or "can do" in result["answer"].lower()
        assert result["sources"] == []


# ═══════════════════════════════════════════════════════════
# RAGTool (without pipeline)
# ═══════════════════════════════════════════════════════════

class TestRAGToolWithoutPipeline:
    def test_rag_without_pipeline(self):
        tool = RAGTool()
        result = tool.execute("What is leave policy?", pipeline=None)
        assert result["success"] is False
        assert "not available" in result["answer"].lower()

    def test_tool_metadata(self):
        tool = RAGTool()
        assert tool.name == "rag_query"
        assert tool.description


# ═══════════════════════════════════════════════════════════
# SummarizeTool (without pipeline)
# ═══════════════════════════════════════════════════════════

class TestSummarizeToolWithoutPipeline:
    def test_summarize_without_pipeline(self):
        tool = SummarizeTool()
        result = tool.execute("Summarize the handbook", pipeline=None)
        assert result["success"] is False


# ═══════════════════════════════════════════════════════════
# CompareTool (without pipeline)
# ═══════════════════════════════════════════════════════════

class TestCompareToolWithoutPipeline:
    def test_compare_without_pipeline(self):
        tool = CompareTool()
        result = tool.execute("Compare A vs B", pipeline=None)
        assert result["success"] is False
