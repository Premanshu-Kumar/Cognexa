import { useState } from "react";

import { changePassword, deletePerson, getPeople, logOut } from "./api.js";
import DeletableRow from "./DeletableRow.jsx";
import { describeLimit } from "./limits.js";
import Password from "./Password.jsx";

export default function Account({ user, limit, onLogout }) {
  const [error, setError] = useState("");

  async function leave() {
    setError("");
    try {
      await logOut();
      onLogout();
    } catch (problem) {
      setError(problem.message);
    }
  }

  return (
    <section className="account" aria-labelledby="account-title">
      <h2 id="account-title">Account</h2>
      <p className="account-name">
        <span>{user.name}</span>
        <button type="button" className="quiet" onClick={leave}>Log out</button>
      </p>
      {error && <p className="problem" role="alert">{error}</p>}
      {limit && (
        <p className="hint">
          {describeLimit(limit)}
          {!limit.message && " Each one comes back after 24 hours."}
        </p>
      )}
      <ChangePassword user={user} />
      {user.admin && <People user={user} />}
    </section>
  );
}

function ChangePassword({ user }) {
  const [open, setOpen] = useState(false);
  const [old, setOld] = useState("");
  const [fresh, setFresh] = useState("");
  const [error, setError] = useState("");
  const [done, setDone] = useState(false);
  const [busy, setBusy] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      await changePassword(old, fresh);
      setOpen(false);
      setDone(true);
      setOld("");
      setFresh("");
    } catch (problem) {
      setError(problem.message);
    }
    setBusy(false);
  }

  return (
    <>
      <details open={open} onToggle={(event) => {
        setOpen(event.currentTarget.open);
        if (event.currentTarget.open) setDone(false);
      }}>
        <summary>Change password</summary>
        <form onSubmit={submit}>
          {/* Tells password managers whose password this is */}
          <input type="text" name="username" autoComplete="username" value={user.name} readOnly hidden />
          <Password id="old-password" label="Current password" value={old} onChange={setOld} />
          <Password id="new-password" label="New password" isNew value={fresh} onChange={setFresh} />
          {error && <p className="problem" role="alert">{error}</p>}
          <button type="submit" className="secondary" disabled={busy}>Change password</button>
        </form>
      </details>
      <p className="account-note" role="status">{done && "Password changed."}</p>
    </>
  );
}

function People({ user }) {
  const [people, setPeople] = useState(null);
  const [error, setError] = useState("");

  async function load() {
    setError("");
    try {
      setPeople(await getPeople());
    } catch (problem) {
      setError(problem.message);
    }
  }

  return (
    <details onToggle={(event) => event.currentTarget.open && load()}>
      <summary>People</summary>
      {error && <p className="problem" role="alert">{error}</p>}
      {people && (
        <ul className="rows">
          {people.map((person) => (
            <DeletableRow key={person.id} name={`the account of ${person.name}`}
              warning={`Delete the account of ${person.name}, with all their chats? This can't be undone.`}
              canDelete={person.id !== user.id}
              onDelete={async () => {
                await deletePerson(person.id);
                setPeople((all) => all.filter((other) => other.id !== person.id));
              }}>
              <span className="document-name">{person.name}{person.id === user.id && " (you)"}</span>
            </DeletableRow>
          ))}
        </ul>
      )}
    </details>
  );
}
