"""
Answer quality on every question
================================
Asks JEV all questions with a real LLM. A free tier can't answer them in one day
(Groq allows 100 requests, and this needs about 360), so every answer is saved at
once. When the limit is reached, run it again later and it continues.

Usage (from the project root):
    python -m evaluation.full                  # ask as many as the limit allows
    python -m evaluation.full --questions 10   # ask at most 10
    python -m evaluation.full --report         # ask nothing, write the report again
    python -m evaluation.full --mark direct-05 right "same amount, other wording"
    python -m evaluation.full --restart        # start again from the first question

Expected facts are found automatically. An answer without them may still be right in
other words, so a person has to read it and --mark it. Marks are kept in reviews.json
and only count for the exact answer that was read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import shutil
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import openai

from backend.agents.orchestrator import JEVOrchestrator
from backend.rag.pipeline import IndexingPipeline

from . import metrics
from .run import HERE, ask, build_pipeline, describe, index_corpus, load_questions
from .sample import judge, render_answer

PROGRESS = HERE / "results" / "full.json"
REVIEWS = HERE / "reviews.json"

LONGEST_WAIT = 90  # seconds; a limit that lasts longer is the daily one
ATTEMPTS = 6
# An answer, its check, a second answer and its check
MOST_REQUESTS = 4

Record = Dict[str, Any]


# ── Asking ───────────────────────────────────────────────────

class PatientClient:
    """
    Passes requests on to an OpenAI client and waits out short limits.

    The app hides a refused request: it checks less, or gives no answer. That is
    right for a user but would spoil a test, so ``problem`` keeps the refusal.
    """

    def __init__(self, client: openai.OpenAI, sleep: Callable[[float], None] = time.sleep):
        self.chat = SimpleNamespace(completions=self)
        completions = client.with_options(max_retries=0).chat.completions
        self._send = completions.with_raw_response.create
        self._sleep = sleep
        self.requests = 0
        self.waited = 0.0
        self.left: Optional[int] = None  # requests left today, if the service says so
        self.problem: Optional[Exception] = None

    def create(self, **request: Any) -> Any:
        for attempt in range(1, ATTEMPTS + 1):
            start = time.perf_counter()
            try:
                response = self._send(**request)
            except openai.BadRequestError:
                self.requests += 1
                raise  # the model's own failure, which users would see too
            except openai.OpenAIError as exc:
                pause = self._pause(exc, attempt)
                if pause is None:
                    self.problem = exc
                    raise
                self._sleep(pause)
                self.waited += time.perf_counter() - start
                continue
            self.requests += 1
            left = response.headers.get("x-ratelimit-remaining-requests", "")
            self.left = int(left) if left.isdigit() else None
            return response.parse()

    @staticmethod
    def _pause(exc: Exception, attempt: int) -> Optional[float]:
        """Seconds to wait before trying again, or None to give up."""
        if attempt == ATTEMPTS:
            return None
        if isinstance(exc, openai.RateLimitError):
            try:
                pause = float(exc.response.headers.get("retry-after", ""))
            except ValueError:
                pause = 2.0 ** attempt
            return pause if pause <= LONGEST_WAIT else None
        if isinstance(exc, (openai.APIConnectionError, openai.InternalServerError)):
            return 2.0 ** attempt
        return None


def in_order(questions: List[Record]) -> List[Record]:
    """Always the same random order, so that a part of them is a fair sample."""
    return random.Random(1).sample(questions, len(questions))


def is_done(question: Record, records: Dict[str, Record]) -> bool:
    """True if this question was answered, and hasn't been edited since."""
    record = records.get(question["id"])
    return record is not None and all(record.get(k) == v for k, v in question.items())


def code_version() -> str:
    """Changes when the code that answers questions does."""
    digest = hashlib.sha256()
    backend = HERE.parent / "backend"
    for path in sorted([*backend.glob("rag/*.py"), *backend.glob("agents/*.py")]):
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()[:10]


def ask_all(
    pipeline: IndexingPipeline,
    client: PatientClient,
    questions: List[Record],
    records: Dict[str, Record],
    save: Callable[[], None],
) -> str:
    """Ask the questions, adding each answer to ``records``. Returns why it stopped."""
    pipeline.generator._client = client
    version = code_version()
    for question in questions:
        if client.left is not None and client.left < MOST_REQUESTS:
            return f"The AI service has {client.left} requests left for now."
        requests, waited = client.requests, client.waited
        # A new orchestrator each time, so no question sees an earlier one
        jev = JEVOrchestrator(
            pipeline=pipeline,
            top_k=pipeline.top_k,
            min_similarity=pipeline.min_similarity,
        )
        record = ask(jev.orchestrate, question, repeats=1)
        if client.problem:
            return f"The AI service refused a request: {str(client.problem)[:300]}"
        record["latency_ms"] -= 1000 * (client.waited - waited)
        record["requests"] = client.requests - requests
        record["date"] = time.strftime("%Y-%m-%d")
        record["code"] = version
        records[question["id"]] = record
        save()
        print(
            f"{question['id']}: {verdict(record, {})}, {record['requests']} requests",
            flush=True,
        )
    return ""


# ── Scoring ──────────────────────────────────────────────────

def fingerprint(answer: str) -> str:
    return hashlib.sha256(answer.encode()).hexdigest()[:12]


def review_of(record: Record, reviews: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What a reader decided about this very answer, if anyone read it."""
    review = reviews.get(record["id"])
    if review and review["answer"] == fingerprint(record["answer"]):
        return review
    return None


def verdict(record: Record, reviews: Dict[str, Any]) -> str:
    """"right", "wrong", or "to read" if only a person can tell."""
    review = review_of(record, reviews)
    if review:
        return review["verdict"]
    if record["error"]:
        return "wrong"
    if record["category"] == "chat":  # never reaches the LLM
        return "right" if record["predicted_intent"] == record["intent"] else "wrong"
    if judge(record):
        return "right"
    if record["pages"] and metrics.is_refusal(record["answer"]):
        return "wrong"
    return "to read"


# ── Report ───────────────────────────────────────────────────

def _score(verdicts: List[str]) -> str:
    """Such as "19 of 20 (95%)", or a range while answers are still unread."""
    right, unread, total = verdicts.count("right"), verdicts.count("to read"), len(verdicts)
    if not total:
        return "–"
    if unread:
        return f"{right} to {right + unread} of {total} ({right / total:.0%} to {(right + unread) / total:.0%})"
    return f"{right} of {total} ({right / total:.0%})"


def _rank(record: Record) -> str:
    if not record["pages"]:
        return "The documents don't have the answer."
    ranks = metrics.gold_ranks(record)
    pages = " and ".join(f"{source} page {page}" for source, page in record["pages"])
    found = f"ranked {' and '.join(map(str, ranks))}" if ranks else "not found"
    return f"Needed: {pages}, {found} by the search."


def _entry(record: Record, reviews: Dict[str, Any]) -> List[str]:
    result = verdict(record, reviews)
    lines = render_answer(record, f"{record['id']} · {result}")
    lines += [_rank(record), ""]
    review = review_of(record, reviews)
    if review:
        lines += [f"Read, and marked {result}: {review['note']}", ""]
    return lines


def render(
    settings: Dict[str, Any], records: List[Record], reviews: Dict[str, Any], total: int
) -> str:
    asked = [r for r in records if r["category"] != "chat"]
    chat = [r for r in records if r["category"] == "chat"]
    results = {r["id"]: verdict(r, reviews) for r in records}

    def of(rows: List[Record]) -> List[str]:
        return [results[r["id"]] for r in rows]

    verdicts = of(asked)
    unread = verdicts.count("to read")
    dates = sorted({r["date"] for r in records})
    versions = len({r["code"] for r in records})
    lines = [
        "# Answer quality on every question",
        "",
        "Generated by `python -m evaluation.full`. Do not edit by hand.",
        "",
        f"- **LLM:** {settings['llm']}, temperature {settings['temperature']}",
        f"- **Asked:** {len(records)} of {total} questions, "
        + (dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}")
        + ("" if len(records) == total else ". They are asked in random order, so this is a fair sample"),
        f"- **Right answers:** {_score(verdicts)}",
    ]
    if unread:
        lines.append(f"- **Still to read:** {unread}, which the automatic check can't judge")
    elif asked:
        low, high = metrics.interval(verdicts.count("right"), len(verdicts))
        lines.append(
            f"- **Margin:** {low:.0%} to {high:.0%}, for other questions like these "
            "(95% interval)"
        )
    if chat:
        lines.append(f"- **Small talk recognized:** {_score(of(chat))}, without the LLM")
    if versions > 1:
        lines.append(f"- **Note:** the code changed in between, so {versions} versions answered")

    lines += ["", "## By question type", "", "| Type | Right answers |", "|---|---:|"]
    groups = [(c, [r for r in asked if r["category"] == c])
              for c in dict.fromkeys(r["category"] for r in sorted(asked, key=lambda r: r["id"]))]
    groups += [
        ("**Used for tuning the search**", [r for r in asked if not r.get("holdout")]),
        ("**Never used for tuning**", [r for r in asked if r.get("holdout")]),
    ]
    lines += [f"| {name} | {_score(of(rows))} |" for name, rows in groups if rows]

    lines += [
        "", "## The Verify step", "",
        "A good check passes right answers and stops wrong ones.", "",
        "| Verify | Right | Wrong | To read |", "|---|---:|---:|---:|",
    ]
    outcomes = Counter(
        ((r["verification"] or {}).get("status", "skipped"), results[r["id"]]) for r in asked
    )
    for status in ("passed", "corrected", "rejected", "skipped"):
        cells = [outcomes[status, result] for result in ("right", "wrong", "to read")]
        if any(cells):
            lines.append(f"| {status} | " + " | ".join(map(str, cells)) + " |")

    if asked:
        times = sorted(r["latency_ms"] / 1000 for r in asked)
        tokens = [r["tokens_used"] for r in asked if r["tokens_used"]]
        slow = times[min(len(times) - 1, int(0.95 * len(times)))]
        lines += [
            "", "## Time and cost", "",
            f"- **Time for a full answer, with its check:** {statistics.median(times):.1f} "
            f"seconds (median), {slow:.1f} for the slowest 5%. Waiting for the service's "
            "limits is not included.",
            f"- **Requests:** {metrics.mean(r['requests'] for r in asked):.1f} per question",
        ]
        if tokens:
            lines.append(f"- **Tokens:** {metrics.mean(tokens):,.0f} per question")

    for title, wanted in (("Wrong answers", "wrong"), ("To read", "to read")):
        rows = [r for r in records if results[r["id"]] == wanted]
        if rows:
            lines += ["", f"# {title}", ""]
            for record in rows:
                lines += _entry(record, reviews)
    return "\n".join(lines).rstrip() + "\n"


def render_all(records: List[Record], reviews: Dict[str, Any]) -> str:
    lines = [
        "# Every answer", "",
        "Generated by `python -m evaluation.full`. Do not edit by hand. "
        "The scores are in [full.md](full.md).", "",
    ]
    for record in sorted(records, key=lambda r: r["id"]):
        lines += _entry(record, reviews)
    return "\n".join(lines).rstrip() + "\n"


# ── Files ────────────────────────────────────────────────────

def load(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def store(path: Path, data: Any) -> None:
    """Write a file in one go, so that stopping halfway can't damage it."""
    path.parent.mkdir(exist_ok=True)
    draft = path.with_name(path.name + ".tmp")
    draft.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    draft.replace(path)


def write_report(progress: Dict[str, Any], questions: List[Record]) -> None:
    records = [progress["records"][q["id"]] for q in questions if is_done(q, progress["records"])]
    if not records:
        print("No questions were answered yet, so there is no report")
        return
    reviews = load(REVIEWS, {})
    report = PROGRESS.with_name("full.md")
    report.write_text(
        render(progress["settings"], records, reviews, len(questions)), encoding="utf-8"
    )
    PROGRESS.with_name("full-answers.md").write_text(
        render_all(records, reviews), encoding="utf-8"
    )
    print(f"{len(records)} of {len(questions)} questions answered. Report: {report}")


def mark(progress: Dict[str, Any], question_id: str, result: str, note: str) -> None:
    """Save what a reader decided about an answer."""
    if question_id not in progress["records"]:
        raise SystemExit(f"{question_id} has no answer yet")
    if result not in ("right", "wrong") or not note.strip():
        raise SystemExit("Say right or wrong, and why")
    answer = progress["records"][question_id]["answer"]
    reviews = load(REVIEWS, {})
    reviews[question_id] = {
        "answer": fingerprint(answer), "verdict": result, "note": note.strip(),
    }
    store(REVIEWS, dict(sorted(reviews.items())))


def run_questions(parser: argparse.ArgumentParser, progress: Dict[str, Any],
                  questions: List[Record], most: Optional[int]) -> None:
    records = progress["records"]
    todo = [q for q in questions if not is_done(q, records)][:most]
    if not todo:
        print("Every question is answered already")
        return
    folder = Path(tempfile.mkdtemp(prefix="rag_full_"))
    try:
        pipeline = build_pipeline(folder)
        generator = pipeline.generator
        if generator.provider == "stub":
            parser.error("needs OPENAI_API_KEY or GROQ_API_KEY in .env")
        index_corpus(pipeline, folder)
        settings = {
            **describe(pipeline),
            "llm": f"{generator.model_name} ({generator.provider})",
            "temperature": generator.temperature,
            "max_tokens": generator.max_tokens,
        }
        if records and settings != progress["settings"]:
            changed = [k for k in settings if settings[k] != progress["settings"].get(k)]
            parser.error(
                f"these settings changed since the first answers: {', '.join(changed)}. "
                "Change them back, or use --restart to ask everything again"
            )
        progress["settings"] = settings
        pipeline.retriever.retrieve(todo[0]["question"])  # loads the models, so no answer waits for them
        reason = ask_all(
            pipeline, PatientClient(generator._client), todo, records,
            save=lambda: store(PROGRESS, progress),
        )
    except KeyboardInterrupt:
        reason = "Stopped."
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if reason:
        print(f"{reason}\nThe answers so far are saved. Run this again later to continue.")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions", type=int, metavar="N", help="ask at most N")
    parser.add_argument("--report", action="store_true", help="only write the report")
    parser.add_argument("--mark", nargs=3, metavar=("ID", "RIGHT|WRONG", "WHY"),
                        help="save what you decided after reading an answer")
    parser.add_argument("--restart", action="store_true",
                        help="ask everything again; the old answers become full-old.json")
    args = parser.parse_args(argv)
    logging.disable(logging.CRITICAL)  # refused requests are reported here

    if args.restart and PROGRESS.exists():
        PROGRESS.replace(PROGRESS.with_name("full-old.json"))
    progress = load(PROGRESS, {"settings": {}, "records": {}})
    questions = in_order(load_questions())
    if args.mark:
        mark(progress, *args.mark)
    elif not args.report:
        run_questions(parser, progress, questions, args.questions)
    write_report(progress, questions)


if __name__ == "__main__":
    main()
