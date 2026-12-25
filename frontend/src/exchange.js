// Turns the API's responses, new or saved, into what the page shows.

import { closestPages, findEvidence } from "./evidence.js";
import { describeCheck, describeFailure } from "./verification.js";

export function toResult(response) {
  if (response.warning) return { status: "failed", error: describeFailure(response.warning) };
  const demo = response.provider === "stub";
  const chunks = response.results || [];
  return {
    status: "done",
    answer: demo ? "" : response.answer,
    evidence: demo ? closestPages(chunks) : findEvidence(response.answer, chunks),
    check: describeCheck(response),
  };
}

export const fromSaved = ({ id, question, response }) => ({
  id: String(id),
  question,
  ...toResult(response),
});

// The last answered questions, for follow-ups such as "And for interns?"
export const toHistory = (exchanges) =>
  exchanges
    .filter((exchange) => exchange.status === "done" && exchange.answer)
    .slice(-4)
    .flatMap((exchange) => [
      { role: "user", content: exchange.question },
      { role: "assistant", content: exchange.answer },
    ]);
