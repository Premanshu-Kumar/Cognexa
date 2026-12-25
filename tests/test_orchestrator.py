"""
Phase 3 — JEV Orchestrator Tests
==================================
Tests for the full Judge → Execute → Verify pipeline.

Run:
    pytest tests/test_orchestrator.py -v
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.rag.pipeline import IndexingPipeline
from backend.agents.orchestrator import JEVOrchestrator


SAMPLE_TEXT = """
Company Leave Policy

Employees are entitled to 20 days of annual leave per calendar year.
Sick leave is provided for up to 10 days per year with a doctor's note.
Maternity leave is 26 weeks as per the Maternity Benefit Act.
Paternity leave is 15 days for the primary caregiver.
Unused annual leave may be carried forward up to a maximum of 5 days.
"""


@pytest.fixture
def vectorstore_dir():
    tmpdir = tempfile.mkdtemp(prefix="rag_p3_vs_")
    yield tmpdir
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def sample_txt_file():
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write(SAMPLE_TEXT)
        path = f.name
    yield path
    os.unlink(path)


@pytest.fixture
def pipeline(sample_txt_file, vectorstore_dir):
    """Create an indexed pipeline in stub mode."""
    p = IndexingPipeline(
        chunk_size=300,
        chunk_overlap=50,
        embedding_model="all-MiniLM-L6-v2",
        persist_directory=vectorstore_dir,
        collection_name="test_phase3_orch",
        top_k=3,
        min_similarity=0.0,
        llm_provider="stub",
    )
    result = p.process_document(sample_txt_file)
    assert result["success"] is True
    return p


@pytest.fixture
def orchestrator(pipeline):
    """JEV orchestrator with heuristic intent detection."""
    return JEVOrchestrator(
        pipeline=pipeline,
        use_llm_intent=False,
        max_memory_turns=10,
        top_k=3,
        min_similarity=0.0,
    )


# ═══════════════════════════════════════════════════════════
# Basic orchestration
# ═══════════════════════════════════════════════════════════

class TestBasicOrchestration:
    def test_rag_query(self, orchestrator):
        result = orchestrator.orchestrate("How many annual leave days?")

        assert result["success"] is True
        assert result["answer"]  # non-empty
        assert "jev" in result
        assert result["jev"]["intent"] == "rag_query"
        assert result["jev"]["tool_used"] == "rag_query"
        assert result["jev"]["orchestration_time_ms"] > 0

    def test_greeting(self, orchestrator):
        result = orchestrator.orchestrate("Hello!")

        assert result["success"] is True
        assert result["answer"]
        assert result["jev"]["intent"] == "greeting"
        assert result["jev"]["tool_used"] == "greeting"

    def test_clarification(self, orchestrator):
        result = orchestrator.orchestrate("")

        assert result["success"] is False
        assert result["jev"]["intent"] == "clarification"

    def test_out_of_scope(self, orchestrator):
        result = orchestrator.orchestrate("Write me a Python script")

        assert result["success"] is True
        assert result["jev"]["intent"] == "out_of_scope"
        assert "can't help" in result["answer"].lower() or "can do" in result["answer"].lower()

    def test_summarize(self, orchestrator):
        result = orchestrator.orchestrate("Summarize the leave policy")

        assert result["success"] is True
        assert result["answer"]
        assert result["jev"]["intent"] == "summarize"

    def test_compare(self, orchestrator):
        result = orchestrator.orchestrate(
            "Compare annual leave and sick leave"
        )

        assert result["success"] is True
        assert result["answer"]
        assert result["jev"]["intent"] == "compare"


# ═══════════════════════════════════════════════════════════
# Memory
# ═══════════════════════════════════════════════════════════

class TestOrchestratorMemory:
    def test_memory_tracks_turns(self, orchestrator):
        orchestrator.orchestrate("Hello!")
        orchestrator.orchestrate("How many leave days?")

        stats = orchestrator.memory.get_stats()
        assert stats["total_queries"] == 2
        assert stats["turns_in_memory"] == 4  # 2 user + 2 assistant

    def test_memory_tracks_tools(self, orchestrator):
        orchestrator.orchestrate("Hello!")
        orchestrator.orchestrate("How many leave days?")

        stats = orchestrator.memory.get_stats()
        assert "greeting" in stats["tool_usage"]
        assert "rag_query" in stats["tool_usage"]


# ═══════════════════════════════════════════════════════════
# Status
# ═══════════════════════════════════════════════════════════

class TestOrchestratorStatus:
    def test_get_status(self, orchestrator):
        status = orchestrator.get_status()
        assert status["orchestrator"] == "JEV"
        assert status["version"] == "0.3.0"
        assert len(status["tools"]) == 6
        assert "routing_table" in status
        assert "memory_stats" in status


# ═══════════════════════════════════════════════════════════
# JEV metadata in response
# ═══════════════════════════════════════════════════════════

class TestJEVMetadata:
    def test_jev_metadata_present(self, orchestrator):
        result = orchestrator.orchestrate("What is the leave policy?")

        jev = result["jev"]
        assert "intent" in jev
        assert "intent_confidence" in jev
        assert "intent_method" in jev
        assert "intent_reasoning" in jev
        assert "tool_used" in jev
        assert "orchestration_time_ms" in jev

    def test_jev_confidence_range(self, orchestrator):
        result = orchestrator.orchestrate("Tell me about annual leave")
        conf = result["jev"]["intent_confidence"]
        assert 0.0 <= conf <= 1.0
