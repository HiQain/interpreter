function buildWSUrl(roomId, { ticket, baseUrl } = {}) {
  if (typeof roomId !== "string" || !roomId.trim()) {
    throw new TypeError("Consultation ID is required");
  }
  if (typeof ticket !== "string" || !ticket.trim()) {
    throw new TypeError("Signaling ticket is required");
  }

  let base = baseUrl ?? import.meta.env?.VITE_SIGNAL_WS_BASE;
  if (!base) {
    const url = new URL(window.location.href || (
      `${window.location.protocol}//${window.location.hostname}`
    ));
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    url.port = "8000";
    url.pathname = "/ws/signal";
    url.search = "";
    url.hash = "";
    base = url.toString();
  }

  const url = new URL(base);
  if (url.protocol !== "ws:" && url.protocol !== "wss:") {
    throw new TypeError("Signaling endpoint must use ws or wss");
  }
  if (url.username || url.password || url.hash) {
    throw new TypeError("Unsupported signaling URL fields");
  }

  url.pathname =
    `${url.pathname.replace(/\/$/, "")}/${encodeURIComponent(roomId.trim())}`;
  url.search = "";
  url.searchParams.set("ticket", ticket);
  return url.toString();
}

export function makeSignalWS(roomId, options = {}) {
  const url = buildWSUrl(roomId, options);

  console.log("Connecting signaling");

  const ws = new WebSocket(url);

  ws.onopen = () => {
    console.log(
      "Signal websocket connected"
    );
  };

  ws.onerror = (e) => {
    console.error(
      "Signal websocket error",
      e
    );
  };

  ws.onclose = (e) => {
    console.warn(
      "Signal websocket closed",
      {
        code: e.code,
        reason: e.reason,
      }
    );
  };

  return ws;
}
