"""
Phase 3 — End-to-End Agentic RAG Tests
========================================
Integration tests that verify the full pipeline:
    User query → JEV Orchestrator → Intent → Tool → RAG → Response

These tests use a real (small) vector store with stub LLM mode.

Run:
    pytest tests/test_agentic_rag.py -v
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.rag.pipeline import IndexingPipeline
from backend.agents.orchestrator import JEVOrchestrator


POLICY_DOC = """
Employee Handbook — Leave Policy

Section 1: Annual Leave
Employees are entitled to 20 days of annual leave per calendar year.
New employees are eligible for annual leave after completing 90 days.
Unused annual leave may be carried forward up to a maximum of 5 days.

Section 2: Sick Leave
Sick leave is provided for up to 10 days per year.
A doctor's note is required for sick leave exceeding 3 consecutive days.

Section 3: Maternity Leave
Maternity leave is 26 weeks as per the Maternity Benefit Act.

Section 4: Paternity Leave
Paternity leave is 15 days for the primary caregiver.

Section 5: Compensation
The base salary range for software engineers is 800,000 to 2,500,000 INR.
Annual bonuses are performance-based and range from 10% to 25% of base salary.
"""


@pytest.fixture(scope="module")
def vectorstore_dir():
    tmpdir = tempfile.mkdtemp(prefix="rag_e2e_")
    yield tmpdir
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture(scope="module")
def policy_file():
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write(POLICY_DOC)
        path = f.name
    yield path
    os.unlink(path)


@pytest.fixture(scope="module")
def orchestrator(policy_file, vectorstore_dir):
    """Fully initialized orchestrator with indexed documents."""
    pipeline = IndexingPipeline(
        chunk_size=300,
        chunk_overlap=50,
        embedding_model="all-MiniLM-L6-v2",
        persist_directory=vectorstore_dir,
        collection_name="test_e2e",
        top_k=5,
        min_similarity=0.0,
        llm_provider="stub",
    )
    result = pipeline.process_document(policy_file)
    assert result["success"] is True

    return JEVOrchestrator(
        pipeline=pipeline,
        use_llm_intent=False,
        max_memory_turns=20,
        top_k=5,
        min_similarity=0.0,
    )


# ═══════════════════════════════════════════════════════════
# End-to-End: RAG queries
# ═══════════════════════════════════════════════════════════

class TestE2ERAG:
    def test_factual_question(self, orchestrator):
        """Standard factual question → RAG tool → grounded answer."""
        result = orchestrator.orchestrate("How many annual leave days?")

        assert result["success"] is True
        assert result["answer"]
        assert result["jev"]["intent"] == "rag_query"
        assert result["jev"]["tool_used"] == "rag_query"
        assert result["result_count"] > 0
        assert len(result["sources"]) > 0

    def test_another_factual_question(self, orchestrator):
        result = orchestrator.orchestrate("What is the sick leave policy?")

        assert result["success"] is True
        assert result["answer"]
        assert result["jev"]["intent"] == "rag_query"

    def test_question_about_compensation(self, orchestrator):
        result = orchestrator.orchestrate("What is the salary range?")

        assert result["success"] is True
        assert result["answer"]


# ═══════════════════════════════════════════════════════════
# End-to-End: Non-RAG intents
# ═══════════════════════════════════════════════════════════

class TestE2ENonRAG:
    def test_greeting_no_retrieval(self, orchestrator):
        """Greetings should NOT trigger retrieval."""
        result = orchestrator.orchestrate("Hi there!")

        assert result["success"] is True
        assert result["jev"]["intent"] == "greeting"
        assert result["result_count"] == 0

    def test_out_of_scope_no_retrieval(self, orchestrator):
        """Out-of-scope requests should NOT trigger retrieval."""
        result = orchestrator.orchestrate("Generate an image of a dog")

        assert result["success"] is True
        assert result["jev"]["intent"] == "out_of_scope"
        assert result["result_count"] == 0


# ═══════════════════════════════════════════════════════════
# End-to-End: Summarization
# ═══════════════════════════════════════════════════════════

class TestE2ESummarize:
    def test_summarize_query(self, orchestrator):
        result = orchestrator.orchestrate("Summarize the leave policy")

        assert result["success"] is True
        assert result["answer"]
        assert result["jev"]["intent"] == "summarize"
        assert result["jev"]["tool_used"] == "summarize"


# ═══════════════════════════════════════════════════════════
# End-to-End: Comparison
# ═══════════════════════════════════════════════════════════

class TestE2ECompare:
    def test_compare_query(self, orchestrator):
        result = orchestrator.orchestrate(
            "Compare maternity leave and paternity leave"
        )

        assert result["success"] is True
        assert result["answer"]
        assert result["jev"]["intent"] == "compare"
        assert result["jev"]["tool_used"] == "compare"


# ═══════════════════════════════════════════════════════════
# End-to-End: Multi-turn conversation
# ═══════════════════════════════════════════════════════════

class TestE2EMultiTurn:
    def test_conversation_flow(self, orchestrator):
        """Simulate a multi-turn conversation."""

        # Turn 1: Greeting
        r1 = orchestrator.orchestrate("Hello!")
        assert r1["jev"]["intent"] == "greeting"

        # Turn 2: Factual question
        r2 = orchestrator.orchestrate("What is the annual leave policy?")
        assert r2["jev"]["intent"] == "rag_query"
        assert r2["answer"]

        # Turn 3: Follow-up (should also be RAG)
        r3 = orchestrator.orchestrate("Can unused leave be carried forward?")
        assert r3["jev"]["intent"] == "rag_query"
        assert r3["answer"]

        # Turn 4: Thank
        r4 = orchestrator.orchestrate("Thanks!")
        assert r4["jev"]["intent"] == "greeting"

        # Verify memory tracked everything
        stats = orchestrator.memory.get_stats()
        assert stats["total_queries"] >= 4


# ═══════════════════════════════════════════════════════════
# End-to-End: Response structure
# ═══════════════════════════════════════════════════════════

class TestE2EResponseStructure:
    def test_response_has_all_fields(self, orchestrator):
        result = orchestrator.orchestrate("How many leave days?")

        # Core fields
        assert "success" in result
        assert "answer" in result
        assert "sources" in result
        assert "result_count" in result
        assert "model" in result
        assert "provider" in result

        # JEV metadata
        assert "jev" in result
        jev = result["jev"]
        assert "intent" in jev
        assert "intent_confidence" in jev
        assert "intent_method" in jev
        assert "intent_reasoning" in jev
        assert "tool_used" in jev
        assert "orchestration_time_ms" in jev
