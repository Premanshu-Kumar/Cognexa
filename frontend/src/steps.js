// Turns what JEV (Judge, Execute, Verify) and the search report into words.

import { pageLabel } from "./evidence.js";

const JUDGED = {
  rag_query: "a question about your documents",
  summarize: "a request for a summary",
  compare: "a request to compare things",
  greeting: "small talk",
  clarification: "a question that needs more detail",
  out_of_scope: "something this assistant can't do",
};

const USED = {
  rag_query: "wrote the answer from",
  summarize: "summarized",
  compare: "compared",
};

function judged({ intent, intent_method: method }) {
  const kind = JUDGED[intent];
  if (!kind) return null;
  if (method === "llm") return `The AI read this as ${kind}.`;
  // Also what a question counts as when its wording says nothing
  if (intent === "rag_query") return `Treated this as ${kind}.`;
  return `This reads like ${kind}.`;
}

function executed({ tool_used: tool, verification }, provider, count) {
  if (!(tool in USED)) return "Sent a standard reply, without a search or the AI.";
  if (!count) return "Searched your documents, but found no passages that match.";
  const passages = count === 1 ? "best passage" : `${count} best passages`;
  if (provider === "stub") {
    return `Searched your documents for the ${passages}. Without an AI key, no answer was written.`;
  }
  if (verification?.reason === "no answer given") {
    return `Searched your documents and read the ${passages}, but the answer isn't there.`;
  }
  return `Searched your documents and ${USED[tool]} the ${passages}.`;
}

function verified({ status, checks = [], reason }) {
  if (status === "passed") {
    return checks.includes("llm")
      ? "Compared every statement with those passages and found nothing unsupported."
      : "Compared the figures with those passages, and they match.";
  }
  if (status === "corrected") return "The first draft failed the check. The second one passed.";
  if (status === "rejected") return "No draft passed the check, so no answer is shown.";
  if (reason === "disabled") return "Checking is switched off on this server.";
  return "There was no answer from your documents to check.";
}

const outOf100 = (share) => Math.round(100 * Math.min(1, Math.max(0, share)));
// The reranking model gives any number, usually from -11 to 11
const rating = (score) => outOf100(1 / (1 + Math.exp(-score)));

function describeScores(chunks) {
  const scored = chunks.filter((chunk) => Number.isFinite(chunk.similarity));
  if (!scored.length) return null;
  const rated = scored.every((chunk) => Number.isFinite(chunk.rerank_score));
  return {
    columns: ["Meaning", "Words", ...(rated ? ["Rating"] : [])],
    rows: scored.map((chunk) => ({
      label: pageLabel(chunk.metadata).replace(/ (?=\d+$)/, "\u00a0"), // keeps "page 3" together
      values: [
        outOf100(chunk.similarity),
        outOf100(chunk.keyword_score || 0),
        ...(rated ? [rating(chunk.rerank_score)] : []),
      ],
    })),
    note: rated
      ? "Scores out of 100. The search looks for passages with a similar meaning and the same words as your question. A second model then reads the best ones and rates them, which decides the order."
      : "Scores out of 100. The search looks for passages with a similar meaning and the same words as your question. Both together decide the order.",
  };
}

function describeCost({ jev, model, provider, tokens_used: tokens }) {
  if (!jev?.orchestration_time_ms) return null;
  const seconds = jev.orchestration_time_ms / 1000;
  const parts = [`Took ${seconds < 0.1 ? "less than 0.1" : seconds.toFixed(1)} seconds`];
  if (tokens && model && provider !== "stub") {
    parts.push(`and ${tokens.toLocaleString("en")} tokens with ${model}`);
  }
  return `${parts.join(" ")}.`;
}

/** Null for chats saved before these details were kept. */
export function describeSteps(response) {
  const { jev, provider, results = [] } = response;
  const scores = describeScores(results);
  const steps = jev?.intent
    ? [
        { name: "Judge", text: judged(jev) },
        { name: "Execute", text: executed(jev, provider, results.length) },
        { name: "Verify", text: verified(jev.verification || {}) },
      ].filter((step) => step.text)
    : [];
  return steps.length || scores ? { steps, scores, cost: describeCost(response) } : null;
}
