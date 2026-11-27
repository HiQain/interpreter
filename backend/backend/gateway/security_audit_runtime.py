"""Shared durable security-audit runtime."""

from .auth import SECRET_KEY
from .database import SessionLocal
from .security_audit import (
    DurableSecurityAuditLog,
    SecurityAuditSettings,
)


SECURITY_AUDIT_SETTINGS = SecurityAuditSettings.from_env(
    fallback_secret=SECRET_KEY,
)

security_audit_log = DurableSecurityAuditLog(
    session_factory=SessionLocal,
    digest_secret=(
        SECURITY_AUDIT_SETTINGS.digest_secret
    ),
)
