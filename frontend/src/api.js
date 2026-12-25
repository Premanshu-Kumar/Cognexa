// Calls to the Flask API. Every failure becomes an Error with a message that
// can be shown to the user.

// A connection can be refused or lost although the server is running. Reading
// again is harmless.
async function read(path) {
  for (const pause of [150, 450]) {
    try {
      return await fetch(path);
    } catch {
      await new Promise((resolve) => setTimeout(resolve, pause));
    }
  }
  return fetch(path);
}

// Anything else is sent once, or a question could be saved twice. A harmless
// request goes first, so that the browser has a connection that works. It is
// free for the next request once the response has been read.
async function send(path, options) {
  if (!options) return read(path);
  await (await read("/api/health")).arrayBuffer();
  return fetch(path, options);
}

// Runs an action whenever the server says that nobody is logged in here
const loggedOut = new EventTarget();
export function whenLoggedOut(action) {
  loggedOut.addEventListener("change", action);
  return () => loggedOut.removeEventListener("change", action);
}

async function open(path, options) {
  let response;
  try {
    response = await send(`/api${path}`, options);
  } catch {
    throw new Error("Can't reach the Cognexa server. Check that it's running, then try again.");
  }
  if (response.status === 401) loggedOut.dispatchEvent(new Event("change"));
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const reason = body?.details || body?.error;
    throw new Error(reason || `The server had a problem (error ${response.status}).`);
  }
  return response;
}

async function request(path, options) {
  const response = await open(path, options);
  return response.json().catch(() => {
    throw new Error("The server sent something this page can't read. Reload the page.");
  });
}

const sendJson = (path, method, body) =>
  request(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const getAccount = () => request("/account");

export const signUp = (name, password) => sendJson("/account", "POST", { name, password });

export const logIn = (name, password) => sendJson("/login", "POST", { name, password });

export const logOut = () => sendJson("/logout", "POST", {});

export const changePassword = (password, newPassword) =>
  sendJson("/account/password", "PUT", { password, new_password: newPassword });

export const getPeople = () => request("/people").then((body) => body.people);

export const deletePerson = (id) => request(`/people/${id}`, { method: "DELETE" });

export const getHealth = () => request("/health");

export const getDocuments = () => request("/documents").then((body) => body.documents);

export const deleteDocument = (id) =>
  request(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" });

export function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/upload", { method: "POST", body: form });
}

export const getChats = () => request("/conversations").then((body) => body.conversations);

export const getChat = (id) => request(`/conversations/${encodeURIComponent(id)}`);

export const deleteChat = (id) =>
  request(`/conversations/${encodeURIComponent(id)}`, { method: "DELETE" });

// Calls onEvents with what happens until the answer is complete, then returns
// the response. The events are described at the chat endpoint in routes.py.
export async function askQuestion(question, chatId, history, onEvents) {
  const response = await open("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      history,
      include_chunks: true,
      session_id: chatId,
      save: true,
      stream: true,
    }),
  });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let unfinished = "";
  let last;
  for (;;) {
    const { done, value } = await reader.read().catch(() => ({ done: true }));
    if (done) break;
    const lines = (unfinished + value).split("\n");
    unfinished = lines.pop();
    const events = lines.map((line) => JSON.parse(line));
    last = events.at(-1) || last;
    if (events.length) onEvents(events);
  }
  if (last?.type === "done") return last.response;
  throw new Error(
    last?.type === "error"
      ? "Cognexa had a problem with this question. Try again in a moment."
      : "The connection to Cognexa was lost before the answer was finished. Check that it's running, then ask again.",
  );
}
