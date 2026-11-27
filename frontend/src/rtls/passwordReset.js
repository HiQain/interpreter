export function readPasswordResetToken(locationLike) {
  const pathname = String(locationLike?.pathname || "");
  if (pathname !== "/reset-password") return null;

  const fragment = String(locationLike?.hash || "");
  const parameters = new URLSearchParams(
    fragment.startsWith("#")
      ? fragment.slice(1)
      : fragment,
  );
  return parameters.get("token") || "";
}

export function clearPasswordResetUrl({
  historyLike,
} = {}) {
  if (typeof historyLike?.replaceState !== "function") return;
  historyLike.replaceState({}, "", "/");
}
