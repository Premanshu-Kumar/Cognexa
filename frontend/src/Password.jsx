import { useState } from "react";

const MIN_LENGTH = 10; // as in backend/accounts.py

export default function Password({ id, label, isNew, value, onChange }) {
  const [shown, setShown] = useState(false);
  return (
    <>
      <label htmlFor={id}>{label}</label>
      <div className="password">
        <input id={id} type={shown ? "text" : "password"} value={value} required
          autoComplete={isNew ? "new-password" : "current-password"} spellCheck={false}
          minLength={isNew ? MIN_LENGTH : undefined} maxLength={200}
          aria-describedby={isNew ? `${id}-hint` : undefined}
          onChange={(event) => onChange(event.target.value)} />
        <button type="button" className="quiet" aria-pressed={shown}
          aria-label={`Show ${label.toLowerCase()}`} onClick={() => setShown(!shown)}>
          {shown ? "Hide" : "Show"}
        </button>
      </div>
      {isNew && <p className="hint" id={`${id}-hint`}>At least {MIN_LENGTH} characters.</p>}
    </>
  );
}
