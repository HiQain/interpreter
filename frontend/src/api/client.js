/**
 * The gateway's HTTP surface.
 *
 * Errors are normalised so callers can show something useful: a failed
 * sign in and an unreachable server both arrive as an ApiError carrying
 * a status and a readable message, never an unhandled rejection.
 */
export class ApiError extends Error {
  constructor(message, { status = 0, detail = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export function createApiClient({
  baseUrl,
  token = null,
  fetcher = globalThis.fetch,
  onUnauthorized = null,
} = {}) {
  if (typeof baseUrl !== "string" || !baseUrl.trim()) {
    throw new TypeError("An API client requires a base url");
  }
  if (typeof fetcher !== "function") {
    throw new TypeError("An API client requires a fetch implementation");
  }
  if (
    onUnauthorized !== null
    && typeof onUnauthorized !== "function"
  ) {
    throw new TypeError(
      "onUnauthorized must be a function or null",
    );
  }

  const root = baseUrl.replace(/\/+$/, "");
  let bearer = token;

  async function call(
    path,
    {
      method = "GET",
      body,
      headers = {},
      authenticated = false,
    } = {},
  ) {
    const options = { method, headers: { ...headers } };
    const requestBearer = authenticated ? bearer : null;

    if (requestBearer) {
      options.headers.Authorization = `Bearer ${requestBearer}`;
    }
    if (body !== undefined) {
      options.body = body;
    }

    let response;
    try {
      response = await fetcher(`${root}${path}`, options);
    } catch (error) {
      // An unreachable gateway should read like any other failure.
      throw new ApiError(
        "Could not reach the server. Check the connection.",
        { status: 0, detail: error?.message || null },
      );
    }

    let payload = {};
    try {
      payload = await response.json();
    } catch {
      payload = {};
    }

    if (!response.ok) {
      const detail =
        typeof payload?.detail === "string" ? payload.detail : null;

      if (response.status === 401 && requestBearer) {
        // A token rejected by an authenticated endpoint is no longer
        // usable. Clear it before notifying the application.
        bearer = null;
        try {
          onUnauthorized?.();
        } catch {
          // UI cleanup failures must never replace the API error.
        }
      }

      throw new ApiError(detail || `Request failed (${response.status})`, {
        status: response.status,
        detail,
      });
    }

    return payload;
  }

  return {
    setToken(next) {
      bearer = next || null;
    },

    get token() {
      return bearer;
    },

    async login(email, password) {
      // The gateway's login route is an OAuth2 password form.
      const form = new URLSearchParams();
      form.set("username", email);
      form.set("password", password);

      const payload = await call("/login", {
        method: "POST",
        body: form,
      });

      bearer = payload.access_token || null;
      return bearer;
    },

    async signup({ email, name, password }) {
      return call("/signup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, name, password }),
      });
    },

    async confirmEmail(token, newPassword) {
      return call("/email-verification/confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          token,
          new_password: newPassword,
        }),
      });
    },

    async resendEmailVerification(email) {
      return call("/email-verification/resend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email }),
      });
    },

    async requestPasswordReset(email) {
      return call("/password-reset/request", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email }),
      });
    },

    async confirmPasswordReset(token, newPassword) {
      return call("/password-reset/confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          token,
          new_password: newPassword,
        }),
      });
    },

    async websocketTicket({
      purpose,
      consultationId,
      role = null,
      language = null,
    }) {
      const payload = await call("/websocket-ticket", {
        method: "POST",
        authenticated: true,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          purpose,
          consultation_id: consultationId,
          role,
          language,
        }),
      });

      if (
        typeof payload.ticket !== "string"
        || !payload.ticket.trim()
      ) {
        throw new ApiError(
          "The server did not return a WebSocket ticket",
          { status: 502 },
        );
      }

      return payload.ticket;
    },

    async logout() {
      try {
        return await call("/logout", {
          method: "POST",
          authenticated: true,
        });
      } finally {
        // The local credential must disappear even when the gateway is
        // unreachable. A successful request also revokes every JWT for
        // this account through the server-side authentication version.
        bearer = null;
      }
    },

    async me() {
      return call("/me", { authenticated: true });
    },

    async consultations() {
      const payload = await call("/consultations", {
        authenticated: true,
      });
      return Array.isArray(payload.consultations)
        ? payload.consultations
        : [];
    },
  };
}
