"""
RAG vs JEV+RAG evaluation
=========================
Indexes the sample HR policies, asks every question in questions.json through
both systems, and writes a report. It also searches with the retrieval
improvements switched off, to show what each one adds.

Questions marked "holdout" were written before the improvements and never used
for tuning. Tune on the others only, or the holdout stops being a fair test.

Usage (from the project root):
    python -m evaluation.run          # offline: search, routing, speed
    python -m evaluation.run --llm    # also scores answers; uses your API key

--llm sends paid requests to the configured provider: about 3 per question, or
up to 5 when JEV has to correct an answer. That is far more than the 100 requests
a day of Groq's free tier. evaluation.full does JEV's part of it over several days.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend.agents.orchestrator import JEVOrchestrator
from backend.config import settings
from backend.rag.pipeline import IndexingPipeline

from . import metrics
from .pdf import build_pdf, read_pages

HERE = Path(__file__).resolve().parent
THRESHOLDS = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]

# Retrieval settings to compare: (keywords, conversation, reranking)
VARIANTS = {
    "vector": (False, False, False),
    "history": (False, True, False),
    "keywords": (True, False, False),
    "both": (True, True, False),
    "rerank": (True, True, True),
}
VARIANT_LABELS = {
    "vector": "Meaning only",
    "history": "+ conversation",
    "keywords": "+ keywords",
    "both": "+ both",
    "rerank": "+ both and reranking",
}

LABELS = {
    "hit_at_1": "Correct page ranked first",
    "hit_at_k": "Correct page in top {k}",
    "mrr": "Mean reciprocal rank",
    "page_recall": "Needed pages found",
    "citation_precision": "Cited pages that are relevant",
    "facts_in_context": "Answer facts reached the LLM",
    "chat_without_search": "Small talk handled without a search",
    "routing_accuracy": "Correct intent",
    "latency_ms_median": "Median time (ms, without LLM)",
    "answer_accuracy": "Correct answers",
    "correct_refusals": "Said \"I don't know\" when it should",
    "wrong_refusals": "Said \"I don't know\" when it shouldn't",
}


def load_questions() -> List[Dict[str, Any]]:
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))


def build_pipeline(folder: Path, **changes: Any) -> IndexingPipeline:
    """The app's own pipeline and settings, with an empty store in ``folder``."""
    options = {
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
        "embedding_model": settings.EMBEDDING_MODEL,
        "persist_directory": str(folder / "store"),
        "top_k": settings.TOP_K,
        "min_similarity": settings.MIN_SIMILARITY,
        "hybrid_search": settings.HYBRID_SEARCH,
        "keyword_weight": settings.KEYWORD_WEIGHT,
        "search_with_history": settings.SEARCH_WITH_HISTORY,
        "rerank_model": settings.RERANK_MODEL,
        "rerank_candidates": settings.RERANK_CANDIDATES,
        "llm_model": settings.LLM_MODEL,
        "openai_api_key": settings.OPENAI_API_KEY,
        "groq_api_key": settings.GROQ_API_KEY,
        "llm_provider": settings.LLM_PROVIDER,
        "temperature": settings.LLM_TEMPERATURE,
        "max_tokens": settings.LLM_MAX_TOKENS,
    }
    return IndexingPipeline(**{**options, **changes})


def describe(pipeline: IndexingPipeline) -> Dict[str, Any]:
    """The search settings behind a result."""
    return {
        "embedding_model": pipeline.embedding_manager.model_name,
        "top_k": pipeline.top_k,
        "min_similarity": pipeline.min_similarity,
        "hybrid_search": pipeline.retriever.hybrid,
        "keyword_weight": pipeline.retriever.keyword_weight,
        "search_with_history": pipeline.retriever.use_history,
        "rerank_model": getattr(pipeline.retriever.reranker, "model_name", None),
        "rerank_candidates": pipeline.retriever.rerank_candidates,
        "chunk_size": pipeline.chunker.chunk_size,
        "chunk_overlap": pipeline.chunker.chunk_overlap,
        "chunks": pipeline.embedding_manager.collection.count(),
    }


def index_corpus(pipeline: IndexingPipeline, folder: Path) -> None:
    for source in sorted((HERE / "corpus").glob("*.txt")):
        path = folder / f"{source.stem}.pdf"
        path.write_bytes(build_pdf(read_pages(source)))
        result = pipeline.process_document(str(path))
        if not result["success"]:
            raise RuntimeError(f"Could not index {source.name}: {result['error']}")


def ask(
    system: Callable[..., Dict[str, Any]], question: Dict[str, Any], repeats: int
) -> Dict[str, Any]:
    """Ask one question and turn the response into a record."""
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = system(
            question["question"], conversation_history=question.get("history")
        )
        timings.append((time.perf_counter() - start) * 1000)

    hits = result.get("results") or []
    pages: Dict[Any, List[Any]] = {}
    for hit in hits:
        key = (hit["metadata"]["source"], hit["metadata"].get("page"))
        pages.setdefault(key, [hit["similarity"], hit.get("exact_match", False)])
    return {
        **question,
        "retrieved": [[*key, *match] for key, match in pages.items()],
        "context": "\n\n".join(hit["text"] for hit in hits),
        "predicted_intent": (result.get("jev") or {}).get("intent"),
        "verification": (result.get("jev") or {}).get("verification"),
        "answer": result.get("answer", ""),
        "error": result.get("error"),
        "tokens_used": result.get("tokens_used"),
        "latency_ms": sorted(timings)[len(timings) // 2],
    }


def score_variants(
    pipeline: IndexingPipeline,
    questions: List[Dict[str, Any]],
    current: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Search with each combination of retrieval improvements (no LLM).
    ``current`` holds the records for the pipeline's own settings, if known.
    """
    retriever = pipeline.retriever
    reranker = retriever.reranker
    original = (retriever.hybrid, retriever.use_history, reranker is not None)

    def search(question, conversation_history=None):
        return retriever.retrieve(
            question,
            min_similarity=pipeline.min_similarity,
            conversation_history=conversation_history,
        )

    variants = {}
    try:
        for name, variant in VARIANTS.items():
            hybrid, use_history, rerank = variant
            if rerank and reranker is None:
                continue
            if current is not None and variant == original:
                rows = current
            else:
                retriever.hybrid, retriever.use_history = hybrid, use_history
                retriever.reranker = reranker if rerank else None
                rows = [ask(search, q, repeats=1) for q in questions]
            variants[name] = {
                "all": metrics.summarize(rows),
                "tuning": metrics.summarize([r for r in rows if not r.get("holdout")]),
                "holdout": metrics.summarize([r for r in rows if r.get("holdout")]),
                "by_category": {
                    category: metrics.summarize(
                        [r for r in rows if r["category"] == category]
                    )
                    for category in dict.fromkeys(q["category"] for q in questions)
                },
            }
    finally:
        retriever.hybrid, retriever.use_history = original[:2]
        retriever.reranker = reranker
    return variants


def evaluate(pipeline: IndexingPipeline, use_llm: bool = False) -> Dict[str, Any]:
    """Run every question through both systems and score them."""
    systems = {
        "rag": pipeline.query,
        "jev": JEVOrchestrator(
            pipeline=pipeline,
            top_k=pipeline.top_k,
            min_similarity=pipeline.min_similarity,
        ).orchestrate,
    }
    questions = load_questions()
    pipeline.query(questions[0]["question"])  # warm up the embedding model

    # Repeats steady the timing of fast searches; slow ones don't need them
    repeats = 1 if use_llm or pipeline.retriever.reranker else 3
    records: Dict[str, List[Dict[str, Any]]] = {name: [] for name in systems}
    for question in questions:
        for name, system in systems.items():
            records[name].append(ask(system, question, repeats))

    failed = [r["id"] for rows in records.values() for r in rows if r["error"]]
    if failed:
        raise RuntimeError(f"Questions failed, so no scores were written: {failed}")

    categories = list(dict.fromkeys(q["category"] for q in questions))
    scores = {}
    for name, rows in records.items():
        scores[name] = metrics.summarize(rows)
        if use_llm:
            scores[name].update(metrics.summarize_answers(rows))
            del scores[name]["latency_ms_median"]  # the LLM dominates it

    return {
        "settings": {
            "date": time.strftime("%Y-%m-%d"),
            **describe(pipeline),
            "llm": pipeline.generator.model_name if use_llm else None,
        },
        "scores": scores,
        "by_category": {
            category: {
                name: metrics.summarize([r for r in rows if r["category"] == category])
                for name, rows in records.items()
            }
            for category in categories
        },
        "variants": score_variants(
            pipeline, questions, current=None if use_llm else records["rag"]
        ),
        "threshold_sweep": metrics.threshold_sweep(records["rag"], THRESHOLDS),
        # The context repeats the corpus, so leave it out of the saved file
        "records": {
            name: [{k: v for k, v in r.items() if k != "context"} for r in rows]
            for name, rows in records.items()
        },
    }


# ── Report ───────────────────────────────────────────────────

def _show(key: str, value: Any) -> str:
    if value is None:
        return "–"
    if key == "mrr":
        return f"{value:.2f}"
    if key == "latency_ms_median":
        return f"{value:.0f}"
    return f"{value:.0%}"


def _pages(record: Dict[str, Any], limit: int = 2) -> str:
    return ", ".join(f"{s} p{p}" for s, p, *_ in record["retrieved"][:limit]) or "nothing"


def _reranking(conf: Dict[str, Any]) -> str:
    if not conf["rerank_model"]:
        return "off"
    return f"on ({conf['rerank_model']}, {conf['rerank_candidates']} candidates)"


def _answerable(records: Dict[str, Any], holdout: bool) -> int:
    return sum(
        1 for r in records["rag"] if r["pages"] and bool(r.get("holdout")) == holdout
    )


def render_report(data: Dict[str, Any]) -> str:
    conf, scores, records = data["settings"], data["scores"], data["records"]
    k = conf["top_k"]
    counts = Counter(r["category"] for r in records["rag"])
    lines = [
        "# RAG vs JEV+RAG evaluation",
        "",
        f"Generated by `python -m evaluation.run` on {conf['date']}. "
        "Do not edit by hand.",
        "",
        f"- **Questions:** {len(records['rag'])} "
        f"({', '.join(f'{n} {c}' for c, n in counts.items())})",
        f"- **Documents:** sample HR policies of a fictional company, {conf['chunks']} chunks",
        f"- **Settings:** {conf['embedding_model']}, top_k={k}, "
        f"min_similarity={conf['min_similarity']}, "
        f"keyword search {'on' if conf['hybrid_search'] else 'off'} "
        f"(weight {conf['keyword_weight']}), "
        f"conversation-aware search {'on' if conf['search_with_history'] else 'off'}, "
        f"reranking {_reranking(conf)}, "
        f"chunks of {conf['chunk_size']} with {conf['chunk_overlap']} overlap",
        f"- **LLM:** {conf['llm'] or 'none, so answer quality is not measured'}",
        "",
        "## Overall",
        "",
        f"Most questions have one correct page, so with {k} results the share of "
        f"relevant citations can't go much above {1 / k:.0%} unless weak matches "
        "are dropped.",
        "",
        "| Metric | RAG | JEV + RAG |",
        "|---|---:|---:|",
    ]
    for key, label in LABELS.items():
        if key in scores["rag"]:
            lines.append(
                f"| {label.format(k=k)} | {_show(key, scores['rag'][key])} "
                f"| {_show(key, scores['jev'][key])} |"
            )

    if conf["llm"]:
        outcomes = Counter(
            (r["verification"] or {}).get("status", "skipped") for r in records["jev"]
        )
        lines += [
            "",
            "Verify step: "
            + ", ".join(f"{count} {status}" for status, count in outcomes.items())
            + ".",
        ]

    lines += [
        "",
        "## What each search improvement adds",
        "",
        f"Correct page ranked first / in top {k}. Settings were tuned on the "
        "tuning questions only; the holdout questions are the fairer test.",
        "",
        f"| Search | Tuning ({_answerable(records, False)}) "
        f"| Holdout ({_answerable(records, True)}) | Median time (ms) |",
        "|---|---:|---:|---:|",
    ]
    for name, scored in data["variants"].items():
        cells = [
            f"{_show('', scored[part]['hit_at_1'])} / {_show('', scored[part]['hit_at_k'])}"
            for part in ("tuning", "holdout")
        ]
        cells.append(_show("latency_ms_median", scored["all"]["latency_ms_median"]))
        lines.append(f"| {VARIANT_LABELS[name]} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## By question type",
        "",
        "Before is meaning-only search; now is JEV + RAG with the settings above.",
        "",
        f"| Type | Questions | Ranked first: before | Now | In top {k}: before | Now "
        "| Correct intent |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for category, both in data["by_category"].items():
        old, jev = data["variants"]["vector"]["by_category"][category], both["jev"]
        cells = [
            _show("", old["hit_at_1"]), _show("", jev["hit_at_1"]),
            _show("", old["hit_at_k"]), _show("", jev["hit_at_k"]),
            _show("", jev["routing_accuracy"]),
        ]
        lines.append(f"| {category} | {jev['questions']} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Choosing MIN_SIMILARITY",
        "",
        "Plain RAG, on all answerable questions. The best cutoff for these "
        "documents may not suit others.",
        "",
        f"| Cutoff | Correct page in top {k} | Pages cited | Relevant citations "
        "| Unanswerable questions blocked |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in data["threshold_sweep"]:
        lines.append(
            f"| {row['threshold']:.2f} | {_show('', row['hit_at_k'])} "
            f"| {row['pages_cited']:.1f} | {_show('', row['citation_precision'])} "
            f"| {_show('', row['unanswerable_blocked'])} |"
        )

    lines += ["", "## Questions to look at", "", "**Wrong intent**", ""]
    wrong = [r for r in records["jev"] if r["predicted_intent"] != r["intent"]]
    lines += [
        f"- \"{r['question']}\": expected {r['intent']}, got {r['predicted_intent']}"
        for r in wrong
    ] or ["- None"]

    sections = [("rag", "RAG"), ("jev", "JEV + RAG")]
    if [r["retrieved"] for r in records["rag"] if r["pages"]] == [
        r["retrieved"] for r in records["jev"] if r["pages"]
    ]:
        sections = [("rag", "both systems, which retrieved the same pages")]
    for name, title in sections:
        lines += ["", f"**Correct page not ranked first ({title})**", ""]
        missed = [
            r for r in records[name]
            if r["pages"] and 1 not in metrics.gold_ranks(r)
        ]
        for r in missed:
            ranks = metrics.gold_ranks(r)
            where = f"ranked {ranks[0]}" if ranks else "not found"
            lines.append(
                f"- [{r['category']}] \"{r['question']}\": correct page {where}; "
                f"top results: {_pages(r)}"
            )
        if not missed:
            lines.append("- None")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--llm", action="store_true", help="score real LLM answers")
    args = parser.parse_args()
    logging.disable(logging.INFO)

    folder = Path(tempfile.mkdtemp(prefix="rag_eval_"))
    try:
        pipeline = build_pipeline(
            folder,
            llm_provider=settings.LLM_PROVIDER if args.llm else "stub",
            temperature=0.0,
        )
        if args.llm and pipeline.generator.provider == "stub":
            parser.error("--llm needs OPENAI_API_KEY or GROQ_API_KEY in .env")

        index_corpus(pipeline, folder)
        data = evaluate(pipeline, use_llm=args.llm)
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    suffix = "-llm" if args.llm else ""
    (out / f"results{suffix}.json").write_text(
        json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    report = out / f"report{suffix}.md"
    report.write_text(render_report(data), encoding="utf-8")
    print(f"Report written to {report}")


if __name__ == "__main__":
    main()
