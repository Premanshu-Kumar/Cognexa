// Calls to the Flask API. Every failure becomes an Error with a message that
// can be shown to the user.

async function request(path, options) {
  let response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch {
    throw new Error("Can't reach the Cognexa server. Check that it's running, then try again.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok || body === null) {
    const reason = body?.details || body?.error;
    throw new Error(reason || `The server had a problem (error ${response.status}).`);
  }
  return body;
}

export const getHealth = () => request("/health");

export const getDocuments = () => request("/documents").then((body) => body.documents);

export const deleteDocument = (id) =>
  request(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" });

export function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/upload", { method: "POST", body: form });
}

export const askQuestion = (question, sessionId, history) =>
  request("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      history,
      include_chunks: true,
      ...(sessionId && { session_id: sessionId }),
    }),
  });
