import { useCallback, useEffect, useRef, useState } from "react";

import { askQuestion, deleteDocument, getDocuments, getHealth, uploadDocument } from "./api.js";
import Documents from "./Documents.jsx";
import { closestPages, findEvidence } from "./evidence.js";
import Exchange from "./Exchange.jsx";
import { describeCheck, describeFailure } from "./verification.js";

const STORAGE_KEY = "cognexa-chat";
const PROVIDERS = { groq: "Groq", openai: "OpenAI" };

// The chat survives a page reload, but not closing the tab
function loadChat() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY));
    if (Array.isArray(saved?.exchanges)) {
      return {
        sessionId: saved.sessionId || null,
        exchanges: saved.exchanges.map((exchange) =>
          exchange.status === "waiting"
            ? { ...exchange, status: "failed", error: "The page was reloaded before the answer arrived." }
            : exchange,
        ),
      };
    }
  } catch {
    // Storage is blocked or damaged: start a new chat
  }
  return { sessionId: null, exchanges: [] };
}

function toResult(response) {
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

export default function App() {
  const [chat, setChat] = useState(loadChat);
  const [draft, setDraft] = useState("");
  const [documents, setDocuments] = useState(null);
  const [documentsError, setDocumentsError] = useState("");
  const [uploads, setUploads] = useState([]);
  const [llm, setLlm] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [panelOpen, setPanelOpen] = useState(false);
  const input = useRef(null);
  const chatNumber = useRef(0); // answers to an abandoned chat are dropped

  const { exchanges } = chat;
  const busy = exchanges.some((exchange) => exchange.status === "waiting");
  const last = exchanges[exchanges.length - 1];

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
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(chat));
    } catch {
      // Storage is full or blocked: the chat just won't survive a reload
    }
  }, [chat]);

  useEffect(() => {
    if (last?.status === "waiting") {
      document.getElementById(`exchange-${last.id}`)?.scrollIntoView({ block: "start" });
    }
  }, [last?.id, last?.status]);

  async function ask(question, replacing) {
    question = question.trim();
    if (!question || busy) return;
    const id = crypto.randomUUID?.() || String(Date.now());
    const number = chatNumber.current;
    const earlier = exchanges.filter((exchange) => exchange.id !== replacing);
    const history = earlier
      .filter((exchange) => exchange.status === "done" && exchange.answer)
      .slice(-4)
      .flatMap((exchange) => [
        { role: "user", content: exchange.question },
        { role: "assistant", content: exchange.answer },
      ]);
    setChat({ ...chat, exchanges: [...earlier, { id, question, status: "waiting" }] });

    let result;
    let sessionId = chat.sessionId;
    try {
      const response = await askQuestion(question, sessionId, history);
      sessionId = response.session_id;
      result = toResult(response);
    } catch (problem) {
      result = { status: "failed", error: problem.message };
    }
    if (number !== chatNumber.current) return;
    setChat((current) => ({
      sessionId,
      exchanges: current.exchanges.map((exchange) =>
        exchange.id === id ? { ...exchange, ...result } : exchange,
      ),
    }));
  }

  function submit(event) {
    event.preventDefault();
    if (busy || !draft.trim()) return;
    ask(draft);
    setDraft("");
  }

  function newChat() {
    chatNumber.current += 1;
    setChat({ sessionId: null, exchanges: [] });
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
          {exchanges.length > 0 && (
            <button type="button" className="new-chat" onClick={newChat}>New chat</button>
          )}
          <button type="button" className="secondary panel-toggle" aria-expanded={panelOpen}
            aria-controls="panel-body" onClick={() => setPanelOpen(!panelOpen)}>
            Documents{documents ? ` (${documents.length})` : ""}
          </button>
        </div>
        <div id="panel-body" className="panel-body" data-open={panelOpen || undefined}>
          <Documents documents={documents} error={documentsError} uploads={uploads}
            onFiles={addFiles} onDelete={removeDocument} onReload={loadDocuments} />
          {PROVIDERS[llm?.provider] && (
            <p className="hint privacy">
              Answers are written by {llm.model} on {PROVIDERS[llm.provider]}. Your questions and
              the matching parts of your documents are sent there.
            </p>
          )}
        </div>
      </header>

      <main>
        <div className="conversation">
          {exchanges.length === 0 && (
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
          {last?.status === "done" && "Answer ready"}
        </p>

        <form className="ask" onSubmit={submit}>
          <label htmlFor="question" className="visually-hidden">Your question</label>
          <textarea id="question" ref={input} rows={1} maxLength={4000} value={draft} autoFocus
            placeholder={exchanges.length ? "Ask a follow-up" : "Ask a question"}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                submit(event);
              }
            }} />
          <button type="submit" className="primary" disabled={busy || !draft.trim()}>Ask</button>
        </form>
      </main>
      {dragging && <div className="drop-note" aria-hidden="true">Drop to add to your documents</div>}
    </div>
  );
}
