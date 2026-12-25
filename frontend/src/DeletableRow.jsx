import { useState } from "react";

/**
 * A list row with a Delete button that asks first. Keyboard focus starts on
 * the harmless choice, and returns to where it was.
 */
export default function DeletableRow({ name, warning, onDelete, canDelete = true, children }) {
  const [step, setStep] = useState("idle"); // idle, asking, deleting, kept
  const [error, setError] = useState("");
  const asking = step === "asking" || step === "deleting";

  async function remove() {
    setStep("deleting");
    setError("");
    try {
      await onDelete();
    } catch (problem) {
      setError(problem.message);
      setStep("kept");
    }
  }

  return (
    <li>
      {children}
      {canDelete && !asking && (
        <button type="button" className="quiet" onClick={() => setStep("asking")}
          autoFocus={step === "kept"} aria-label={`Delete ${name}`}>
          Delete
        </button>
      )}
      {asking && (
        <div className="confirm">
          <p>{warning}</p>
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
