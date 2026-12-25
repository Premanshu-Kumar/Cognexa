import { useRef } from "react";

import DeletableRow from "./DeletableRow.jsx";

const TYPES = ".pdf,.docx,.txt";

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
        <ul className="rows">
          {documents.map((document) => (
            <DeletableRow key={document.document_id} name={document.source}
              warning="Delete this document? New answers won't use it. Saved chats keep what they quote from it."
              onDelete={() => remove(document)}>
              <span className="document-name">{document.source}</span>
            </DeletableRow>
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
