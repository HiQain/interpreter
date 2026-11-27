import { useEffect, useState } from "react";
import { ApiError } from "../api/client.js";
import {
  clearPasswordResetUrl,
} from "../rtls/passwordReset.js";

export default function ResetPassword({ api, token }) {
  const [password, setPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [busy, setBusy] = useState(false);
  const [complete, setComplete] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    clearPasswordResetUrl({
      historyLike: window.history,
    });
  }, []);

  async function submit(event) {
    event.preventDefault();
    if (busy || complete) return;

    setError("");

    if (!token) {
      setError("This password reset link is missing or invalid.");
      return;
    }
    if (password !== confirmation) {
      setError("Passwords do not match.");
      return;
    }

    setBusy(true);
    try {
      await api.confirmPasswordReset(token, password);
      setPassword("");
      setConfirmation("");
      setComplete(true);
    } catch (failure) {
      setError(
        failure instanceof ApiError
          ? failure.message
          : "Password could not be reset. Please try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  function returnToSignIn() {
    window.location.assign("/");
  }

  return (
    <div className="auth-shell">
      <main className="auth-card">
        <div className="auth-card__brand">MEDUNO</div>

        {complete ? (
          <>
            <h1 className="auth-card__title">Password updated</h1>
            <p className="auth-card__subtitle">
              Your password has been reset. You can now sign in with
              the new password.
            </p>
            <button
              className="btn btn--primary"
              style={{
                width: "100%",
                justifyContent: "center",
              }}
              type="button"
              onClick={returnToSignIn}
            >
              Return to sign in
            </button>
          </>
        ) : (
          <>
            <h1 className="auth-card__title">Reset password</h1>
            <p className="auth-card__subtitle">
              Choose a new secure passphrase for your MEDUNO account.
            </p>

            <form className="auth-form" onSubmit={submit}>
              <label className="field">
                <span className="field__label">New password</span>
                <input
                  className="field__control"
                  type="password"
                  autoComplete="new-password"
                  required
                  minLength={15}
                  maxLength={128}
                  value={password}
                  onChange={(event) => {
                    setPassword(event.target.value);
                  }}
                />
                <span className="field__hint">
                  Use at least 15 characters. Spaces and passphrases are
                  allowed.
                </span>
              </label>

              <label className="field">
                <span className="field__label">
                  Confirm new password
                </span>
                <input
                  className="field__control"
                  type="password"
                  autoComplete="new-password"
                  required
                  minLength={15}
                  maxLength={128}
                  value={confirmation}
                  onChange={(event) => {
                    setConfirmation(event.target.value);
                  }}
                />
              </label>

              {error && (
                <p className="auth-form__error" role="alert">
                  {error}
                </p>
              )}

              <button
                className="btn btn--primary"
                style={{
                  width: "100%",
                  justifyContent: "center",
                }}
                type="submit"
                disabled={busy}
              >
                {busy ? "Resetting…" : "Reset password"}
              </button>
            </form>
          </>
        )}
      </main>
    </div>
  );
}
