import { useCallback, useEffect, useState } from "react";
import { ApiError } from "../api/client.js";

export default function Consultations({
  api,
  profile,
  onOpen,
  onSignOut,
}) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      setItems(await api.consultations());
    } catch (failure) {
      if (failure instanceof ApiError && failure.status === 401) {
        onSignOut();
        return;
      }
      setError(
        failure instanceof ApiError
          ? failure.message
          : "Could not load your consultations.",
      );
    } finally {
      setLoading(false);
    }
  }, [api, onSignOut]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="app">
      <header className="app__header">
        <div className="brand">
          <span className="brand__mark">MEDUNO</span>
          <span className="brand__sub">Live interpreter</span>
        </div>

        <div className="app__header-spacer" />

        <span className="chip">
          <span className="chip__dot chip__dot--good" />
          {profile?.name || profile?.email}
        </span>

        <button className="btn btn--ghost" onClick={onSignOut}>
          Sign out
        </button>
      </header>

      <div className="app__body">
        <main className="stage">
          <div className="lobby" style={{ width: "min(640px, 100%)" }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 12,
                marginBottom: 6,
              }}
            >
              <h1 style={{ margin: 0, flex: 1 }}>Your consultations</h1>
              <button
                className="btn btn--ghost"
                onClick={load}
                disabled={loading}
              >
                Refresh
              </button>
            </div>

            <p>
              Open a consultation to become reachable in it. The call is
              placed once both of you are there.
            </p>

            {error && (
              <p className="notice" role="alert">
                {error}
              </p>
            )}

            {loading ? (
              <p className="field__hint">Loading…</p>
            ) : items.length === 0 ? (
              <p className="panel__empty" style={{ margin: "24px 0" }}>
                You are not assigned to any consultation yet. Access is
                granted by the clinic, not from this screen, so that
                nobody can add themselves to someone else&apos;s
                consultation.
              </p>
            ) : (
              <ul
                style={{
                  listStyle: "none",
                  margin: 0,
                  padding: 0,
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                }}
              >
                {items.map((item) => (
                  <li key={item.consultation_id} className="turn">
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 12,
                      }}
                    >
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div className="turn__who">
                          You are the {item.role}
                        </div>
                        <p
                          className="turn__translated"
                          style={{ margin: "0 0 2px" }}
                        >
                          {item.consultation_id}
                        </p>
                        <p className="turn__source" style={{ margin: 0 }}>
                          with {item.counterpart}
                        </p>
                      </div>

                      <button
                        className="btn btn--primary"
                        onClick={() =>
                          onOpen({
                            consultationId: item.consultation_id,
                            role: item.role,
                            counterpart: item.counterpart,
                          })
                        }
                      >
                        Open
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
