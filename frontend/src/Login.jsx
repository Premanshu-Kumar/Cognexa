import { useState } from "react";

import { logIn, signUp } from "./api.js";
import Password from "./Password.jsx";

export default function Login({ first, canSignUp, onLogin }) {
  const [creating, setCreating] = useState(first);
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      onLogin((await (creating ? signUp : logIn)(name, password)).user);
    } catch (problem) {
      setError(problem.message);
      setBusy(false);
    }
  }

  return (
    <main className="login">
      <h1>Cognexa</h1>
      <h2>{creating ? "Create your account" : "Log in"}</h2>
      <p>
        {first
          ? "Nobody has an account yet. The first one, yours, can also delete the accounts of others."
          : "Ask questions about your documents, and see the page each answer comes from."}
      </p>
      <form onSubmit={submit}>
        <label htmlFor="name">Name</label>
        <input id="name" name="username" autoComplete="username" autoCapitalize="none"
          spellCheck={false} maxLength={40} required autoFocus value={name}
          onChange={(event) => setName(event.target.value)} />
        <Password id="password" label="Password" isNew={creating} value={password}
          onChange={setPassword} />
        {creating && !first && (
          <p className="hint">
            Everyone with an account can read, add and delete the documents. Other people can’t
            open your chats, but whoever runs Cognexa could read them on its computer.
          </p>
        )}
        {error && <p className="problem" role="alert">{error}</p>}
        <button type="submit" className="primary" disabled={busy}>
          {creating ? "Create account" : "Log in"}
        </button>
      </form>
      {canSignUp && !first && (
        <button type="button" className="switch"
          onClick={() => {
            setCreating(!creating);
            setError("");
          }}>
          {creating ? "I already have an account" : "Create an account"}
        </button>
      )}
    </main>
  );
}
