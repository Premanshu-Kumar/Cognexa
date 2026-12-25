"""
JEV Agents Package  (Phase 3)
==============================
Provides the JEV (Judge → Execute → Verify) orchestration layer
that sits between the Flask API and the existing RAG pipeline.

Key components:
    IntentDetector   — classifies user queries into actionable intents
    ToolRegistry     — manages tools the orchestrator can invoke
    AgentMemory      — lightweight conversation state tracker
    QueryRouter      — maps intents to tools
    JEVOrchestrator  — the main orchestration brain
"""

from .intent import IntentDetector, Intent
from .tools import ToolRegistry, BaseTool
from .memory import AgentMemory
from .router import QueryRouter
from .orchestrator import JEVOrchestrator

__all__ = [
    "IntentDetector",
    "Intent",
    "ToolRegistry",
    "BaseTool",
    "AgentMemory",
    "QueryRouter",
    "JEVOrchestrator",
]
