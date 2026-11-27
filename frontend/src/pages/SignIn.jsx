import { useState } from "react";
import { ApiError } from "../api/client.js";
import {
  isEmailVerificationRequired,
} from "../rtls/emailVerification.js";

export default function SignIn({ api, onSignedIn }) {
  const [mode, setMode] = useState("signin");
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [pendingEmail, setPendingEmail] = useState("");

  const creating = mode === "signup";
  const resetRequesting =
    mode === "password-reset-request";
  const verificationPending =
    mode === "verification-pending";

  async function submit(event) {
    event.preventDefault();
    if (busy) return;

    setBusy(true);
    setError("");
    setNotice("");

    try {
      if (resetRequesting) {
        const result = await api.requestPasswordReset(email);
        setPassword("");
        setNotice(
          result?.message
          || (
            "If the address can receive email, "
            + "a password reset link has been sent."
          ),
        );
        return;
      }

      if (creating) {
        const result = await api.signup({
          email,
          name,
          password,
        });
        setPendingEmail(email);
        setPassword("");
        setNotice(
          result?.message
          || "Check your email for a verification link.",
        );
        setMode("verification-pending");
        return;
      }

      const token = await api.login(email, password);
      if (!token) throw new ApiError("The server did not return a session");

      const profile = await api.me();
      onSignedIn({ token, profile });
    } catch (failure) {
      if (
        !creating
        && !resetRequesting
        && failure instanceof ApiError
        && isEmailVerificationRequired(failure)
      ) {
        setPendingEmail(email.trim());
        setPassword("");
        setNotice(
          "Verify your email address before signing in. "
          + "You can request a new secure link below.",
        );
        setMode("verification-pending");
        return;
      }

      setError(
        failure instanceof ApiError
          ? failure.message
          : "Something went wrong. Please try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function resendVerification() {
    if (busy || !pendingEmail) return;

    setBusy(true);
    setError("");
    setNotice("");

    try {
      const result = await api.resendEmailVerification(
        pendingEmail,
      );
      setNotice(
        result?.message
        || "If the address can receive email, a new link was sent.",
      );
    } catch (failure) {
      setError(
        failure instanceof ApiError
          ? failure.message
          : "Could not request another verification email.",
      );
    } finally {
      setBusy(false);
    }
  }

  if (verificationPending) {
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
              <h1>Check your email</h1>
              <p>
                We sent a secure verification link to the address
                provided. Verify it before signing in or joining a
                consultation.
              </p>

              {notice && <p className="notice">{notice}</p>}
              {error && (
                <p className="notice" role="alert">
                  {error}
                </p>
              )}

              <button
                className="btn btn--primary"
                style={{
                  width: "100%",
                  justifyContent: "center",
                }}
                type="button"
                disabled={busy}
                onClick={resendVerification}
              >
                {busy ? "Please wait…" : "Resend verification email"}
              </button>

              <button
                className="btn btn--ghost"
                style={{
                  width: "100%",
                  justifyContent: "center",
                  marginTop: 10,
                }}
                type="button"
                disabled={busy}
                onClick={() => {
                  setMode("signin");
                  setError("");
                  setNotice("");
                }}
              >
                Back to sign in
              </button>
            </section>
          </main>
        </div>
      </div>
    );
  }

  return (
    <div className="app">
      <header className="app__header">
        <div className="brand">
          <span className="brand__mark">MEDUNO</span>
          <span className="brand__sub">Live interpreter</span>
        </div>
      </header>

      <div className="app__body">
        <main className="stage">
          <form className="lobby" onSubmit={submit}>
            <h1>
              {resetRequesting
                ? "Reset your password"
                : creating
                  ? "Create an account"
                  : "Sign in"}
            </h1>
            <p>
              {resetRequesting
                ? (
                  "Enter your email address. If it can receive email, "
                  + "we will send a secure reset link."
                )
                : creating
                  ? (
                    "You will be able to join the consultations "
                    + "you are assigned to."
                  )
                  : "Use the account your clinic set up for you."}
            </p>

            {notice && (
              <p className="notice" aria-live="polite">
                {notice}
              </p>
            )}
            {error && (
              <p className="notice" role="alert">
                {error}
              </p>
            )}

            <label className="field">
              <span className="field__label">Email</span>
              <input
                className="field__control"
                type="email"
                autoComplete="username"
                required
                value={email}
                onChange={(event) => setEmail(event.target.value)}
              />
            </label>

            {creating && (
              <label className="field">
                <span className="field__label">Full name</span>
                <input
                  className="field__control"
                  required
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                />
              </label>
            )}

            {!resetRequesting && (
              <label className="field">
                <span className="field__label">Password</span>
                <input
                  className="field__control"
                  type="password"
                  autoComplete={
                    creating ? "new-password" : "current-password"
                  }
                  required
                  minLength={creating ? 15 : undefined}
                  maxLength={creating ? 128 : undefined}
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                />
                {creating && (
                  <span className="field__hint">
                    Use at least 15 characters. Spaces and passphrases
                    are allowed.
                  </span>
                )}
              </label>
            )}

            <button
              className="btn btn--primary"
              style={{ width: "100%", justifyContent: "center" }}
              type="submit"
              disabled={busy}
            >
              {busy
                ? "Please wait…"
                : resetRequesting
                  ? "Send password reset link"
                  : creating
                    ? "Create account"
                    : "Sign in"}
            </button>

            {!creating && !resetRequesting && (
              <button
                type="button"
                className="btn btn--ghost"
                style={{
                  width: "100%",
                  justifyContent: "center",
                  marginTop: 10,
                }}
                disabled={busy}
                onClick={() => {
                  setMode("password-reset-request");
                  setPassword("");
                  setError("");
                  setNotice("");
                }}
              >
                Forgot password?
              </button>
            )}

            <p className="field__hint" style={{ marginTop: 16 }}>
              {resetRequesting
                ? "Remembered your password?"
                : creating
                  ? "Already have an account?"
                  : "No account yet?"}{" "}
              <button
                type="button"
                className="btn btn--ghost"
                style={{ padding: "4px 10px" }}
                onClick={() => {
                  if (resetRequesting) {
                    setMode("signin");
                  } else {
                    setMode(creating ? "signin" : "signup");
                  }
                  setPassword("");
                  setError("");
                  setNotice("");
                }}
              >
                {resetRequesting
                  ? "Back to sign in"
                  : creating
                    ? "Sign in"
                    : "Create one"}
              </button>
            </p>
          </form>
        </main>
      </div>
    </div>
  );
}
