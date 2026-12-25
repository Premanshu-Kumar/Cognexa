import { useRef, useState } from "react";

const TYPES = ".pdf,.docx,.txt";

function DocumentRow({ document, onDelete }) {
  const [step, setStep] = useState("idle"); // idle, asking, deleting, kept
  const [error, setError] = useState("");

  async function remove() {
    setStep("deleting");
    setError("");
    try {
      await onDelete(document);
    } catch (problem) {
      setError(problem.message);
      setStep("kept");
    }
  }

  const asking = step === "asking" || step === "deleting";

  // Keyboard focus starts on the harmless choice, and returns to where it was
  return (
    <li>
      <span className="document-name">{document.source}</span>
      {!asking && (
        <button type="button" className="quiet" onClick={() => setStep("asking")}
          autoFocus={step === "kept"}
          aria-label={`Delete ${document.source}`}>
          Delete
        </button>
      )}
      {asking && (
        <div className="confirm">
          <p>Delete this document? Answers will no longer use it.</p>
          <button type="button" className="danger" onClick={remove} disabled={step === "deleting"}>
            {step === "deleting" ? "Deleting…" : "Delete"}
          </button>
          <button type="button" className="quiet" onClick={() => setStep("kept")}
            disabled={step === "deleting"} autoFocus>
            Keep
          </button>
        </div>
      )}
      {error && <p className="problem" role="alert">{error}</p>}
    </li>
  );
}

export default function Documents({ documents, error, uploads, onFiles, onDelete, onReload }) {
  const picker = useRef(null);
  const title = useRef(null);

  async function remove(document) {
    await onDelete(document);
    title.current?.focus(); // the button that had focus is gone
  }

  return (
    <section className="documents" aria-labelledby="documents-title">
      <h2 id="documents-title" ref={title} tabIndex={-1}>Documents</h2>
      {error && (
        <div className="problem" role="alert">
          <p>{error}</p>
          <button type="button" className="quiet" onClick={onReload}>Try again</button>
        </div>
      )}
      {documents && (
        <ul className="document-list">
          {documents.map((document) => (
            <DocumentRow key={document.document_id} document={document} onDelete={remove} />
          ))}
        </ul>
      )}
      <div aria-live="polite">
        {uploads.map((upload) => (
          <p key={upload.id} className={upload.failed ? "problem" : "upload"}>
            <span className="document-name">{upload.name}</span> {upload.message}
          </p>
        ))}
      </div>
      <input ref={picker} type="file" accept={TYPES} multiple hidden
        onChange={(event) => {
          onFiles([...event.target.files]);
          event.target.value = ""; // so the same file can be picked again
        }} />
      <button type="button" className="secondary" onClick={() => picker.current.click()}>
        Add documents
      </button>
      <p className="hint">Or drop files anywhere on this page. PDF, Word or text, up to 16 MB each.</p>
    </section>
  );
}
