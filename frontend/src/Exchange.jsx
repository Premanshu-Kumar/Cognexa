import { useEffect, useState } from "react";

import { pageLabel } from "./evidence.js";
import { readable } from "./exchange.js";
import Markdown from "./Markdown.jsx";

const STAGES = {
  searching: "Searching your documents…",
  writing: "Writing the answer…",
  rewriting: "The first draft had something your documents don't support. Writing it again…",
};

function Waiting({ stage = "searching" }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 8000);
    return () => clearTimeout(timer);
  }, []);
  return (
    <p className="waiting">
      {slow
        ? "Still working. This can take up to a minute when the AI service is busy."
        : STAGES[stage]}
    </p>
  );
}

function Check({ check }) {
  return (
    <details className={`check check-${check.tone}`} open={check.tone === "warning"}>
      <summary>
        <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
          {check.tone === "good" ? (
            <path d="M2.5 8.5 6.5 12.5 13.5 3.5" />
          ) : (
            <path d="M8 3v6.5M8 12.4v.6" />
          )}
        </svg>
        {check.label}
      </summary>
      <p>{check.detail}</p>
      {check.problems?.length > 0 && (
        <ul>{check.problems.map((problem, i) => <li key={i}>{problem}</li>)}</ul>
      )}
    </details>
  );
}

function Steps({ steps: { steps, scores, cost } }) {
  return (
    <details className="steps">
      <summary>How this was answered</summary>
      {steps.length > 0 && (
        <ol>
          {steps.map(({ name, text }) => (
            <li key={name}><strong>{name}</strong> {text}</li>
          ))}
        </ol>
      )}
      {scores && (
        <>
          <table>
            <thead>
              <tr>
                <th scope="col">Passage</th>
                {scores.columns.map((name) => <th key={name} scope="col">{name}</th>)}
              </tr>
            </thead>
            <tbody>
              {scores.rows.map(({ label, values }, i) => (
                <tr key={i}>
                  <th scope="row">{label}</th>
                  {values.map((value, j) => <td key={j}>{value}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
          <p>{scores.note}</p>
        </>
      )}
      {cost && <p>{cost}</p>}
    </details>
  );
}

function Evidence({ evidence }) {
  const { matching, searched } = evidence;
  if (!matching.length && !searched.length) return null;
  return (
    <aside className="evidence" aria-label="Sources">
      {matching.map((page) => (
        <figure key={page.key}>
          <figcaption>{pageLabel(page)}</figcaption>
          <blockquote>
            {page.parts.map((part, i) => (
              <span key={i}>{part.marked ? <mark>{part.text}</mark> : part.text} </span>
            ))}
          </blockquote>
        </figure>
      ))}
      {searched.length > 0 && (
        <details className="searched">
          <summary>
            {matching.length ? "Also searched" : "Searched"} {searched.length}{" "}
            {searched.length === 1 ? "page" : "pages"}
          </summary>
          <ul>{searched.map((page) => <li key={page.key}>{pageLabel(page)}</li>)}</ul>
        </details>
      )}
    </aside>
  );
}

export default function Exchange({ exchange, onRetry, canRetry }) {
  const { question, status, draft, evidence, check, steps, error, fresh, unsaved } = exchange;
  const drafting = Boolean(draft?.text);
  const text = drafting ? readable(draft.text) : exchange.answer;
  return (
    <article className={fresh ? "exchange fresh" : "exchange"} id={`exchange-${exchange.id}`}>
      <h2>{question}</h2>
      <div className={drafting ? "answer draft" : "answer"} aria-busy={status === "waiting"}>
        {status === "waiting" && !drafting && <Waiting stage={draft?.stage} />}
        {status === "failed" && (
          <div className="failure" role="alert">
            <p>{error}</p>
            <button type="button" onClick={onRetry} disabled={!canRetry}>Ask again</button>
          </div>
        )}
        {text && <Markdown text={text} />}
        {drafting && (
          <p className="waiting">
            {draft.stage === "checking"
              ? "Checking this draft against your documents…"
              : "This is a draft. It isn’t checked yet."}
          </p>
        )}
        {status === "done" && (
          <>
            {check && <Check check={check} />}
            {steps && <Steps steps={steps} />}
            {unsaved && (
              <p className="problem">
                This answer couldn’t be saved. Copy it if you want to keep it.
              </p>
            )}
          </>
        )}
      </div>
      {status === "done" && <Evidence evidence={evidence} />}
    </article>
  );
}
