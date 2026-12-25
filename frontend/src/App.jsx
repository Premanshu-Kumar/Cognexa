import { useCallback, useEffect, useRef, useState } from "react";

import Account from "./Account.jsx";
import { deleteDocument, getAccount, getDocuments, getHealth, uploadDocument } from "./api.js";
import Chats from "./Chats.jsx";
import Documents from "./Documents.jsx";
import Exchange from "./Exchange.jsx";
import { describeLimit, isLow } from "./limits.js";
import { useChats } from "./useChats.js";

const PROVIDERS = { groq: "Groq", openai: "OpenAI" };

export default function App({ user, onLogout }) {
  const chats = useChats();
  const [draft, setDraft] = useState("");
  const [documents, setDocuments] = useState(null);
  const [documentsError, setDocumentsError] = useState("");
  const [uploads, setUploads] = useState([]);
  const [llm, setLlm] = useState(null);
  const [limit, setLimit] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [panelOpen, setPanelOpen] = useState(false);
  const input = useRef(null);

  const { exchanges, busy, ask } = chats;
  const last = exchanges[exchanges.length - 1];
  // Not twice, if the last question was refused for the same reason
  const showLimit = isLow(limit) && (!limit.message || last?.error !== limit.message);

  const loadDocuments = useCallback(async () => {
    try {
      setDocuments(await getDocuments());
      setDocumentsError("");
    } catch (problem) {
      setDocumentsError(problem.message);
    }
  }, []);

  useEffect(() => {
    loadDocuments();
    getHealth().then((health) => setLlm(health.llm), () => {});
  }, [loadDocuments]);

  useEffect(() => {
    // At the start, and after each question. The server checks it in any case.
    if (!busy) getAccount().then((account) => setLimit(account.questions), () => {});
  }, [busy]);

  useEffect(() => {
    // Show a new question, or the end of a chat that was opened
    if (last) document.getElementById(`exchange-${last.id}`)?.scrollIntoView({ block: "start" });
  }, [last?.id]);

  function submit(event) {
    event.preventDefault();
    if (busy || !chats.isLoaded || !draft.trim()) return;
    ask(draft);
    setDraft("");
  }

  function newChat() {
    chats.open(null);
    setPanelOpen(false);
    input.current?.focus();
  }

  async function addFiles(files) {
    const batch = files.map((file) => ({
      id: `${file.name}-${Math.random()}`, name: file.name, file, message: "is waiting…",
    }));
    setUploads(batch);
    const update = (id, change) =>
      setUploads((current) => current.map((u) => (u.id === id ? { ...u, ...change } : u)));

    // One at a time: reading a document keeps the server busy
    for (const { id, file } of batch) {
      update(id, { message: "is being read…" });
      try {
        const result = await uploadDocument(file);
        const message = result.duplicate
          ? "was already added."
          : result.replaced_documents.length
            ? "was replaced with the new version."
            : "was added.";
        update(id, { message });
        await loadDocuments();
      } catch (problem) {
        update(id, { message: `wasn't added. ${problem.message.replace(/[^.!?]$/, "$&.")}`, failed: true });
      }
    }
  }

  async function removeDocument(document) {
    await deleteDocument(document.document_id);
    setUploads([]);
    await loadDocuments();
  }

  async function removeChat(id) {
    await chats.remove(id);
    input.current?.focus(); // the button that had focus is gone
  }

  const hasFiles = (event) => [...event.dataTransfer.types].includes("Files");
  const empty = documents?.length === 0;

  return (
    <div
      className="app"
      data-dragging={dragging || undefined}
      onDragOver={(event) => {
        if (!hasFiles(event)) return;
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
      }}
      onDrop={(event) => {
        if (!hasFiles(event)) return;
        event.preventDefault();
        setDragging(false);
        setPanelOpen(true);
        addFiles([...event.dataTransfer.files]);
      }}
    >
      <header className="panel">
        <div className="panel-top">
          <h1>Cognexa</h1>
          {chats.openId && (
            <button type="button" className="new-chat" onClick={newChat}>New chat</button>
          )}
          <button type="button" className="secondary panel-toggle" aria-expanded={panelOpen}
            aria-controls="panel-body" onClick={() => setPanelOpen(!panelOpen)}>
            Menu
          </button>
        </div>
        <div id="panel-body" className="panel-body" data-open={panelOpen || undefined}>
          <Chats chats={chats.list} openId={chats.openId} busy={busy} onDelete={removeChat}
            onOpen={(id) => {
              chats.open(id);
              setPanelOpen(false);
            }} />
          <Documents documents={documents} error={documentsError} uploads={uploads}
            onFiles={addFiles} onDelete={removeDocument} onReload={loadDocuments} />
          <Account user={user} limit={limit} onLogout={onLogout} />
          <p className="hint privacy">
            Everyone with an account can read, add and delete the documents. Your chats are saved
            on the computer that runs Cognexa, and other people can’t open them here.{" "}
            {PROVIDERS[llm?.provider] && (<>
              Answers are written by {llm.model} on {PROVIDERS[llm.provider]}. Your questions and
              the matching parts of your documents are sent there.
            </>)}
          </p>
        </div>
      </header>

      <main>
        <div className="conversation">
          {chats.failure && (
            <div className="failure" role="alert">
              <p>{chats.failure}</p>
              <button type="button" onClick={chats.retry}>Try again</button>
            </div>
          )}
          {!chats.isLoaded && !chats.failure && <p className="waiting">Opening the chat…</p>}
          {!chats.openId && (
            <div className="welcome">
              <h2>{empty ? "Add a document to start" : "What do you want to know?"}</h2>
              <p>
                Cognexa answers from your documents only, and shows you the page.{" "}
                <mark>The document’s own words are highlighted like this.</mark>
              </p>
              {documents?.length > 0 && (
                <ul className="starters">
                  {documents.slice(0, 3).map((document) => (
                    <li key={document.document_id}>
                      <button type="button" onClick={() => ask(`Summarize ${document.source}`)}>
                        Summarize {document.source}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
          {exchanges.map((exchange) => (
            <Exchange key={exchange.id} exchange={exchange} canRetry={!busy}
              onRetry={() => ask(exchange.question, exchange.id)} />
          ))}
        </div>
        <p className="visually-hidden" role="status">
          {last?.status === "waiting" && "Looking for an answer"}
          {last?.fresh && last.status === "done" && "Answer ready"}
        </p>

        <form className="ask" onSubmit={submit}>
          {showLimit && <p id="limit" className="hint">{describeLimit(limit)}</p>}
          <div className="ask-row">
            <label htmlFor="question" className="visually-hidden">Your question</label>
            <textarea id="question" ref={input} rows={1} maxLength={4000} value={draft} autoFocus
              aria-describedby={showLimit ? "limit" : undefined}
              placeholder={exchanges.length ? "Ask a follow-up" : "Ask a question"}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                  submit(event);
                }
              }} />
            <button type="submit" className="primary" disabled={busy || !chats.isLoaded || !draft.trim()}>Ask</button>
          </div>
        </form>
      </main>
      {dragging && <div className="drop-note" aria-hidden="true">Drop to add to your documents</div>}
    </div>
  );
}
