import { useEffect, useState } from "react";
import { ApiError } from "../api/client.js";
import {
  clearEmailVerificationUrl,
} from "../rtls/emailVerification.js";

export default function VerifyEmail({
  api,
  token,
  historyLike = window.history,
  onContinue = () => window.location.replace("/"),
}) {
  const [status, setStatus] = useState(
    token ? "ready" : "error",
  );
  const [message, setMessage] = useState(
    token
      ? "Choose a new password to finish verifying your account."
      : "This verification link is missing its token.",
  );
  const [password, setPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    // Remove the bearer credential from the address bar and
    // browser history immediately after App captures it.
    clearEmailVerificationUrl({ historyLike });
  }, [historyLike]);

  async function submit(event) {
    event.preventDefault();
    if (busy || !token) return;

    if (password !== confirmation) {
      setStatus("error");
      setMessage("The passwords do not match.");
      return;
    }

    setBusy(true);
    setStatus("verifying");
    setMessage("Securing and verifying your account…");

    try {
      const result = await api.confirmEmail(
        token,
        password,
      );
      setPassword("");
      setConfirmation("");
      setStatus("success");
      setMessage(
        result?.message || "Email verified successfully",
      );
    } catch (failure) {
      setStatus("error");
      setMessage(
        failure instanceof ApiError
          ? failure.message
          : "Email verification could not be completed.",
      );
    } finally {
      setBusy(false);
    }
  }

  const canSubmit =
    Boolean(token)
    && password.length >= 15
    && password.length <= 128
    && confirmation.length > 0
    && !busy;

  return (
    <div className="app">
      <header className="app__header">
        <div className="brand">
          <span className="brand__mark">MEDUNO</span>
          <span className="brand__sub">Email security</span>
        </div>
      </header>

      <div className="app__body">
        <main className="stage">
          <section className="lobby" aria-live="polite">
            <h1>
              {status === "success"
                ? "Email verified"
                : status === "verifying"
                  ? "Verifying email"
                  : status === "error" && !token
                    ? "Verification failed"
                    : "Secure your account"}
            </h1>

            <p>{message}</p>

            {token && status !== "success" && (
              <form onSubmit={submit}>
                <label className="field">
                  <span className="field__label">
                    New password
                  </span>
                  <input
                    className="field__control"
                    type="password"
                    autoComplete="new-password"
                    minLength={15}
                    maxLength={128}
                    required
                    value={password}
                    onChange={(event) => {
                      setPassword(event.target.value);
                      if (status === "error") {
                        setStatus("ready");
                      }
                    }}
                  />
                </label>

                <label className="field">
                  <span className="field__label">
                    Confirm new password
                  </span>
                  <input
                    className="field__control"
                    type="password"
                    autoComplete="new-password"
                    minLength={15}
                    maxLength={128}
                    required
                    value={confirmation}
                    onChange={(event) => {
                      setConfirmation(event.target.value);
                      if (status === "error") {
                        setStatus("ready");
                      }
                    }}
                  />
                </label>

                <p className="notice">
                  Use at least 15 characters. This password
                  replaces any password entered before email
                  ownership was confirmed.
                </p>

                <button
                  className="btn btn--primary"
                  style={{
                    width: "100%",
                    justifyContent: "center",
                  }}
                  type="submit"
                  disabled={!canSubmit}
                >
                  {busy
                    ? "Securing account…"
                    : "Set password and verify email"}
                </button>
              </form>
            )}

            {(status === "success" || !token) && (
              <button
                className="btn btn--primary"
                style={{
                  width: "100%",
                  justifyContent: "center",
                }}
                type="button"
                onClick={onContinue}
              >
                Continue to sign in
              </button>
            )}
          </section>
        </main>
      </div>
    </div>
  );
}
