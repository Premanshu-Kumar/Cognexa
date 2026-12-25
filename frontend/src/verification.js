// Turns the API's verification result into words. The wording must not claim
// more than was checked.

const LIMIT = "The check can miss mistakes, so open the source if it matters.";

export function describeCheck(response) {
  const { verification } = response.jev || {};
  if (response.provider === "stub") {
    return {
      tone: "warning",
      label: "No AI key set",
      detail:
        "Cognexa found the closest pages, but it can't write an answer yet. Add GROQ_API_KEY or OPENAI_API_KEY to the .env file and restart it.",
    };
  }
  if (!verification) return null;

  const { status, checks = [], problems = [], reason } = verification;
  const full = checks.includes("llm");
  if (status === "passed") {
    return full
      ? {
          tone: "good",
          label: "Verified",
          detail: `Every statement was compared with your documents, and nothing unsupported was found. ${LIMIT}`,
        }
      : {
          tone: "good",
          label: "Figures verified",
          detail: `Numbers, dates and codes match your documents. Other statements weren't checked. ${LIMIT}`,
        };
  }
  if (status === "corrected") {
    return {
      tone: "good",
      label: full ? "Verified after a rewrite" : "Figures verified after a rewrite",
      detail: `The first draft had something your documents don't support, so it was written again and passed. ${LIMIT}`,
      problems,
    };
  }
  if (status === "rejected") {
    return {
      tone: "warning",
      label: "Couldn't be verified",
      detail: "Two drafts had something your documents don't support, so no answer is shown.",
      problems,
    };
  }
  if (reason === "no answer given") {
    return {
      tone: "neutral",
      label: "Not in your documents",
      detail: "The closest pages don't answer this. Try other words, or add a document that covers it.",
    };
  }
  if (reason === "disabled") {
    return {
      tone: "neutral",
      label: "Not checked",
      detail: "Answer checking is switched off on this server (JEV_VERIFY=0).",
    };
  }
  return null; // small talk: nothing to check
}

// The API answers with a warning when the AI service fails
export function describeFailure(warning) {
  if (/429|rate.?limit/i.test(warning)) {
    return "The AI service has reached its limit. Wait a minute and try again. If it keeps happening, the daily limit may be used up.";
  }
  if (/401|invalid api key/i.test(warning)) {
    return "The AI service didn't accept the key in the .env file. Check the key, then restart Cognexa.";
  }
  return "The AI service couldn't answer. Try again in a moment.";
}
