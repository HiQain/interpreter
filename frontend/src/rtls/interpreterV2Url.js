export function buildInterpreterV2Url({
  endpoint,
  ticket,
  consultationId,
  role,
  language,
} = {}) {
  for (const [name, value] of Object.entries({
    endpoint, ticket, consultationId, role, language,
  })) {
    if (typeof value !== "string" || !value.trim()) {
      throw new TypeError(`${name} is required`);
    }
  }

  if (role !== "patient" && role !== "doctor") {
    throw new TypeError("Role must be patient or doctor");
  }

  const url = new URL(endpoint);
  if (url.protocol !== "ws:" && url.protocol !== "wss:") {
    throw new TypeError("Interpreter endpoint must use ws or wss");
  }
  if (url.username || url.password || url.hash) {
    throw new TypeError("Interpreter endpoint contains unsupported URL fields");
  }
  if (!url.pathname.endsWith("/ws/interpreter/v2")) {
    throw new TypeError("Expected the V2 interpreter endpoint");
  }

  url.search = "";
  url.searchParams.set("ticket", ticket);
  url.searchParams.set("consultation_id", consultationId.trim());
  url.searchParams.set("role", role);
  url.searchParams.set("language", language.trim().toLowerCase());
  return url.toString();
}
