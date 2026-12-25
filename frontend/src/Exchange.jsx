import { useEffect, useState } from "react";

import { pageLabel } from "./evidence.js";
import Markdown from "./Markdown.jsx";

function Waiting() {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 8000);
    return () => clearTimeout(timer);
  }, []);
  return (
    <p className="waiting">
      {slow
        ? "Still working. This can take up to a minute when the AI service is busy."
        : "Reading your documents and checking the answer…"}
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
  const { question, status, answer, evidence, check, error, fresh, unsaved } = exchange;
  return (
    <article className={fresh ? "exchange fresh" : "exchange"} id={`exchange-${exchange.id}`}>
      <h2>{question}</h2>
      <div className="answer" aria-busy={status === "waiting"}>
        {status === "waiting" && <Waiting />}
        {status === "failed" && (
          <div className="failure" role="alert">
            <p>{error}</p>
            <button type="button" onClick={onRetry} disabled={!canRetry}>Ask again</button>
          </div>
        )}
        {status === "done" && (
          <>
            {answer && <Markdown text={answer} />}
            {check && <Check check={check} />}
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
