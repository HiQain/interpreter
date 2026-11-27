export function isEmailVerificationRequired(error) {
  return (
    error?.status === 403
    && error?.message === "Email verification required"
  );
}

export function readEmailVerificationToken(locationLike) {
  const pathname = String(locationLike?.pathname || "");
  if (pathname !== "/verify-email") return null;

  const parameters = new URLSearchParams(
    String(locationLike?.search || ""),
  );
  return parameters.get("token") || "";
}

export function clearEmailVerificationUrl({
  historyLike,
} = {}) {
  if (typeof historyLike?.replaceState !== "function") return;
  historyLike.replaceState({}, "", "/");
}
