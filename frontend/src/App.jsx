import {
  useCallback,
  useEffect,
  useMemo,
  useState,
} from "react";
import { createApiClient } from "./api/client.js";
import SignIn from "./pages/SignIn.jsx";
import VerifyEmail from "./pages/VerifyEmail.jsx";
import ResetPassword from "./pages/ResetPassword.jsx";
import Consultations from "./pages/Consultations.jsx";
import CallWebRTC from "./pages/CallWebRTC.jsx";
import {
  readEmailVerificationToken,
} from "./rtls/emailVerification.js";
import {
  readPasswordResetToken,
} from "./rtls/passwordReset.js";
import "./styles/call.css";

const API_BASE =
  import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

const TOKEN_KEY = "meduno.session";

function readStoredToken() {
  try {
    return window.localStorage.getItem(TOKEN_KEY) || null;
  } catch {
    // Private browsing and blocked storage both land here; the session
    // simply does not survive a reload.
    return null;
  }
}

function storeToken(token) {
  try {
    if (token) window.localStorage.setItem(TOKEN_KEY, token);
    else window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    // Not being able to remember a session is not worth an error.
  }
}

export default function App() {
  const verificationToken = useMemo(
    () => readEmailVerificationToken(window.location),
    [],
  );
  const passwordResetToken = useMemo(
    () => readPasswordResetToken(window.location),
    [],
  );
  const [token, setToken] = useState(readStoredToken);
  const [profile, setProfile] = useState(null);
  const [consultation, setConsultation] = useState(null);
  const [restoring, setRestoring] = useState(Boolean(token));

  const clearSession = useCallback(() => {
    storeToken(null);
    setToken(null);
    setProfile(null);
    setConsultation(null);
  }, []);

  // The client holds the token internally, so it is rebuilt when the
  // token changes. Only rejected bearer-authenticated requests invoke
  // the global session-expiry cleanup.
  const api = useMemo(
    () => createApiClient({
      baseUrl: API_BASE,
      token,
      onUnauthorized: clearSession,
    }),
    [clearSession, token],
  );

  // A stored token may have expired while the tab was closed.
  useEffect(() => {
    if (!token) {
      setRestoring(false);
      return undefined;
    }

    let cancelled = false;

    (async () => {
      try {
        const me = await api.me();
        if (!cancelled) setProfile(me);
      } catch {
        if (!cancelled) {
          clearSession();
        }
      } finally {
        if (!cancelled) setRestoring(false);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [api, clearSession, token]);

  function signIn({ token: next, profile: me }) {
    storeToken(next);
    setToken(next);
    setProfile(me);
  }

  async function signOut() {
    try {
      await api.logout();
    } catch {
      // Local sign-out must still complete if the gateway is offline.
      // The request error does not preserve the browser credential.
    } finally {
      clearSession();
    }
  }

  if (passwordResetToken !== null) {
    return (
      <ResetPassword
        api={api}
        token={passwordResetToken}
      />
    );
  }

  if (verificationToken !== null) {
    return (
      <VerifyEmail
        api={api}
        token={verificationToken}
      />
    );
  }

  if (restoring) {
    return (
      <div className="app">
        <div className="app__body">
          <main className="stage">
            <p className="panel__empty" style={{ margin: "auto" }}>
              Restoring your session…
            </p>
          </main>
        </div>
      </div>
    );
  }

  if (!token || !profile) {
    return <SignIn api={api} onSignedIn={signIn} />;
  }

  if (!consultation) {
    return (
      <Consultations
        api={api}
        profile={profile}
        onOpen={setConsultation}
        onSignOut={signOut}
      />
    );
  }

  return (
    <CallWebRTC
      consultationId={consultation.consultationId}
      role={consultation.role}
      counterpart={consultation.counterpart}
      profile={profile}
      api={api}
      asrVocabulary={
        consultation.asrVocabulary
        || consultation.asr_vocabulary
        || null
      }
      onLeave={() => setConsultation(null)}
    />
  );
}
