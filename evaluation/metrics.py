"""
Evaluation metrics
==================
Pure functions that score one system's records.

A record is a question from questions.json plus what the system did:
    retrieved   [[source, page, similarity, exact_match], ...] best first,
                one per page
    context     text of the retrieved chunks
    predicted_intent, answer, latency_ms
"""

from __future__ import annotations

import re
import statistics
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from backend.agents.verifier import plain_text
from backend.rag.generation import is_refusal

Record = Dict[str, Any]


def normalize(text: str) -> str:
    """Lower-case, and drop whitespace runs and digit separators."""
    text = re.sub(r"(?<=\d),(?=\d)", "", plain_text(text).lower())
    return " ".join(text.split())


def contains_facts(text: str, facts: List[List[str]]) -> bool:
    """True if every fact appears; each fact is a list of accepted wordings."""
    text = normalize(text)
    return all(any(normalize(option) in text for option in fact) for fact in facts)


def gold_ranks(record: Record) -> List[int]:
    """1-based ranks at which a correct page was retrieved."""
    gold = {tuple(p) for p in record["pages"]}
    return [
        rank
        for rank, (source, page, *_) in enumerate(record["retrieved"], start=1)
        if (source, page) in gold
    ]


def mean(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    return sum(values) / len(values) if values else None


def interval(successes: int, total: int) -> Tuple[float, float]:
    """The range the true rate is likely in (95%, Wilson score interval)."""
    z = 1.96
    rate, spread = successes / total, z * z / total
    centre = rate + spread / 2
    margin = z * ((rate * (1 - rate) + spread / 4) / total) ** 0.5
    return (centre - margin) / (1 + spread), (centre + margin) / (1 + spread)


def summarize(records: List[Record]) -> Dict[str, Any]:
    """Score a list of records. A metric that doesn't apply is None."""
    answerable = [r for r in records if r["pages"]]
    factual = [r for r in answerable if r["facts"]]
    chat = [r for r in records if r["category"] == "chat"]
    routed = [r for r in records if r["predicted_intent"] is not None]
    latencies = [r["latency_ms"] for r in records]

    def score(rows: List[Record], fn: Callable[[Record], float]) -> Optional[float]:
        return mean(float(fn(r)) for r in rows)

    return {
        "questions": len(records),
        # Correct page ranked first / anywhere in the results
        "hit_at_1": score(answerable, lambda r: 1 in gold_ranks(r)),
        "hit_at_k": score(answerable, lambda r: bool(gold_ranks(r))),
        "mrr": score(answerable, lambda r: 1 / min(gold_ranks(r), default=float("inf"))),
        # Share of the needed pages found, and of the cited pages that matter
        "page_recall": score(answerable, lambda r: len(gold_ranks(r)) / len(r["pages"])),
        "citation_precision": score(
            answerable, lambda r: len(gold_ranks(r)) / max(len(r["retrieved"]), 1)
        ),
        # The facts needed for the answer reached the LLM
        "facts_in_context": score(factual, lambda r: contains_facts(r["context"], r["facts"])),
        "chat_without_search": score(chat, lambda r: not r["retrieved"]),
        "routing_accuracy": score(routed, lambda r: r["predicted_intent"] == r["intent"]),
        "latency_ms_median": statistics.median(latencies) if latencies else None,
    }


def summarize_answers(records: List[Record]) -> Dict[str, Any]:
    """Score generated answers. Only meaningful with a real LLM."""
    factual = [r for r in records if r["facts"]]
    unanswerable = [r for r in records if r["category"] == "unanswerable"]
    return {
        "answer_accuracy": mean(
            float(contains_facts(r["answer"], r["facts"])) for r in factual
        ),
        "correct_refusals": mean(float(is_refusal(r["answer"])) for r in unanswerable),
        "wrong_refusals": mean(float(is_refusal(r["answer"])) for r in factual),
    }


def threshold_sweep(records: List[Record], thresholds: List[float]) -> List[Dict[str, Any]]:
    """Show what each MIN_SIMILARITY would keep and drop."""
    rows = []
    for threshold in thresholds:
        kept = [
            {**r, "retrieved": [
                h for h in r["retrieved"] if h[2] >= threshold or h[3]
            ]}
            for r in records
        ]
        answerable = [r for r in kept if r["pages"]]
        unanswerable = [r for r in kept if r["category"] == "unanswerable"]
        rows.append({
            "threshold": threshold,
            "hit_at_k": mean(float(bool(gold_ranks(r))) for r in answerable),
            "pages_cited": mean(len(r["retrieved"]) for r in answerable),
            "citation_precision": mean(
                len(gold_ranks(r)) / max(len(r["retrieved"]), 1) for r in answerable
            ),
            "unanswerable_blocked": mean(float(not r["retrieved"]) for r in unanswerable),
        })
    return rows
