// Turns the API's responses, new or saved, into what the page shows.

import { closestPages, findEvidence } from "./evidence.js";
import { describeSteps } from "./steps.js";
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
    steps: describeSteps(response),
  };
}

// What is shown while an answer is being made: the stage, and the draft so far
export function follow(draft, events) {
  let { stage, text } = draft || { stage: "searching", text: "" };
  for (const event of events) {
    if (event.type === "text") {
      text += event.text;
    } else if (event.type === "status") {
      stage = event.status;
      if (stage !== "checking") text = ""; // a new draft starts
    }
  }
  return { stage, text };
}

// A draft often stops inside a bold phrase: show that as bold, not as asterisks
export function readable(draft) {
  const text = draft.replace(/[\s*]+$/, "");
  const open = text.slice(text.lastIndexOf("\n") + 1).split("**").length % 2 === 0;
  return open ? `${text}**` : text;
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
