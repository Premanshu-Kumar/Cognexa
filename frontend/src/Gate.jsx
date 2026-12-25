import { useCallback, useEffect, useState } from "react";

import { getAccount, whenLoggedOut } from "./api.js";
import App from "./App.jsx";
import Login from "./Login.jsx";

/** Shows Cognexa to people who are logged in, and the login to everyone else. */
export default function Gate() {
  const [account, setAccount] = useState(null);
  const [problem, setProblem] = useState("");

  const load = useCallback(async () => {
    setProblem("");
    try {
      setAccount(await getAccount());
    } catch (failure) {
      setProblem(failure.message);
    }
  }, []);

  useEffect(() => {
    load();
    return whenLoggedOut(load); // also when it happened in another tab
  }, [load]);

  if (problem) {
    return (
      <div className="login failure" role="alert">
        <p>{problem}</p>
        <button type="button" onClick={load}>Try again</button>
      </div>
    );
  }
  if (!account) return <p className="login waiting">Opening Cognexa…</p>;
  if (!account.user) {
    return (
      <Login first={account.first} canSignUp={account.sign_up}
        onLogin={(user) => setAccount({ ...account, user })} />
    );
  }
  // The key drops everything the previous person had open
  return (
    <App key={account.user.id} user={account.user}
      onLogout={() => {
        history.replaceState(null, "", location.pathname); // the open chat was theirs
        setAccount(null);
        load();
      }} />
  );
}
