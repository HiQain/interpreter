"""Durable, privacy-preserving security audit persistence.

Only bounded security codes and keyed digests are stored. Raw account
identities, network addresses, consultation identifiers, credentials,
tokens, and exception messages never enter the audit table.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import time
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .models import SecurityAuditEvent


LOGGER = logging.getLogger("meduno.security_audit")

_CODE_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_REQUEST_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$"
)
_ALLOWED_OUTCOMES = {
    "allowed",
    "denied",
    "error",
    "success",
}


class SecurityAuditConfigurationError(ValueError):
    pass


class SecurityAuditMaintenanceError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class SecurityAuditSettings:
    environment: str
    digest_secret: str
    retention_days: int

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
        *,
        fallback_secret: str | None = None,
    ):
        environment = (
            os.environ
            if environment is None
            else environment
        )

        mode = str(
            environment.get("MEDUNO_ENV")
            or "development"
        ).strip().lower()

        configured = str(
            environment.get("MEDUNO_AUDIT_SECRET")
            or ""
        ).strip()
        fallback = str(fallback_secret or "").strip()

        if mode in {"production", "prod"} and not configured:
            raise SecurityAuditConfigurationError(
                "Production requires MEDUNO_AUDIT_SECRET"
            )

        if configured:
            if len(configured.encode("utf-8")) < 32:
                raise SecurityAuditConfigurationError(
                    "MEDUNO_AUDIT_SECRET must contain "
                    "at least 32 bytes"
                )

            if (
                fallback
                and hmac.compare_digest(
                    configured,
                    fallback,
                )
            ):
                raise SecurityAuditConfigurationError(
                    "Security audit secret must differ "
                    "from the JWT secret"
                )

            secret = configured
        else:
            if not fallback:
                raise SecurityAuditConfigurationError(
                    "Development security audit requires "
                    "a fallback secret"
                )

            # Development remains zero-configuration while using a
            # stable, domain-separated key rather than the JWT key
            # directly. Production never permits this fallback.
            secret = hmac.new(
                fallback.encode("utf-8"),
                b"meduno-security-audit-v1",
                hashlib.sha256,
            ).hexdigest()

        retention_raw = str(
            environment.get(
                "MEDUNO_AUDIT_RETENTION_DAYS"
            )
            or "365"
        ).strip()

        try:
            retention_days = int(retention_raw)
        except (TypeError, ValueError) as error:
            raise SecurityAuditConfigurationError(
                "MEDUNO_AUDIT_RETENTION_DAYS must be "
                "an integer from 30 to 2555"
            ) from error

        if (
            str(retention_days) != retention_raw
            or not 30 <= retention_days <= 2555
        ):
            raise SecurityAuditConfigurationError(
                "MEDUNO_AUDIT_RETENTION_DAYS must be "
                "an integer from 30 to 2555"
            )

        return cls(
            environment=mode,
            digest_secret=secret,
            retention_days=retention_days,
        )


def _validated_code(
    value: object,
    *,
    label: str,
    maximum: int,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")

    normalized = value.strip().lower()

    if not normalized and allow_empty:
        return ""

    if (
        not normalized
        or len(normalized) > maximum
        or _CODE_PATTERN.fullmatch(normalized) is None
    ):
        raise ValueError(f"{label} is invalid")

    return normalized


def _validated_request_id(value: object | None) -> str | None:
    if value is None:
        return None

    if not isinstance(value, str):
        raise ValueError("request_id must be a string")

    normalized = value.strip()

    if not normalized:
        return None

    if (
        len(normalized) > 64
        or _REQUEST_ID_PATTERN.fullmatch(normalized) is None
    ):
        raise ValueError("request_id is invalid")

    return normalized


class DurableSecurityAuditLog:
    """Writes one append-only audit event in its own transaction."""

    def __init__(
        self,
        *,
        session_factory,
        digest_secret: str,
        clock_ms: Callable[[], float] | None = None,
        logger: logging.Logger | None = None,
    ):
        secret = (
            digest_secret.encode("utf-8")
            if isinstance(digest_secret, str)
            else b""
        )

        if len(secret) < 32:
            raise SecurityAuditConfigurationError(
                "Security audit digest secret must contain "
                "at least 32 bytes"
            )

        if not callable(session_factory):
            raise SecurityAuditConfigurationError(
                "Security audit session factory is required"
            )

        if clock_ms is not None and not callable(clock_ms):
            raise SecurityAuditConfigurationError(
                "Security audit clock must be callable"
            )

        self.session_factory = session_factory
        self.digest_secret = secret
        self.clock_ms = clock_ms or (
            lambda: time.time() * 1000
        )
        self.logger = logger or LOGGER

        # Process-local counters contain no patient identifiers,
        # consultation identifiers, or exception messages.
        self._write_metrics_lock = threading.Lock()
        self._write_success_total = 0
        self._write_failure_total = 0
        self._persistence_failure_total = 0
        self._persistence_unavailable = False

    def write_metrics(self) -> dict[str, int]:
        """Return a thread-safe snapshot of audit write results."""
        with self._write_metrics_lock:
            return {
                "success_total": self._write_success_total,
                "failure_total": self._write_failure_total,
            }



    def persistence_status(self) -> dict:
        """Process-local audit storage status, no identifiers."""
        with self._write_metrics_lock:
            return {
                "unavailable": self._persistence_unavailable,
                "persistence_failure_total": (
                    self._persistence_failure_total
                ),
            }

    def _digest(
        self,
        *,
        domain: str,
        value: object | None,
    ) -> str | None:
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError(
                f"{domain} identifier must be a string"
            )

        normalized = value.strip()

        if not normalized:
            return None

        if len(normalized) > 512:
            raise ValueError(
                f"{domain} identifier is too long"
            )

        message = (
            domain.encode("ascii")
            + b"\0"
            + normalized.encode("utf-8")
        )

        return hmac.new(
            self.digest_secret,
            message,
            hashlib.sha256,
        ).hexdigest()

    def note_atomic_commit(self) -> None:
        """Account for an already committed atomic audit event."""
        with self._write_metrics_lock:
            self._write_success_total += 1
            recovered = self._persistence_unavailable
            self._persistence_unavailable = False

        if recovered:
            try:
                self.logger.info(
                    "AUDIT_PERSISTENCE_RECOVERED"
                )
            except Exception:
                pass

    def note_atomic_persistence_failure(self) -> None:
        """Account for a failed atomic DB transaction."""
        with self._write_metrics_lock:
            self._write_failure_total += 1
            self._persistence_failure_total += 1

            first_outage = (
                not self._persistence_unavailable
            )
            self._persistence_unavailable = True

        try:
            self.logger.warning(
                "Security audit atomic transaction failed"
            )
        except Exception:
            pass

        if first_outage:
            try:
                self.logger.error(
                    "AUDIT_PERSISTENCE_UNAVAILABLE"
                )
            except Exception:
                pass

    def prepare_event(
        self,
        *,
        action: str,
        outcome: str,
        resource_type: str,
        actor_identity: str | None = None,
        resource_identity: str | None = None,
        reason_code: str = "",
        request_id: str | None = None,
        network_identity: str | None = None,
    ) -> SecurityAuditEvent:
        """Build a validated event without writing to the database."""
        normalized_action = _validated_code(
            action,
            label="action",
            maximum=64,
        )
        normalized_outcome = _validated_code(
            outcome,
            label="outcome",
            maximum=16,
        )

        if normalized_outcome not in _ALLOWED_OUTCOMES:
            raise ValueError("outcome is invalid")

        normalized_resource_type = _validated_code(
            resource_type,
            label="resource_type",
            maximum=32,
        )
        normalized_reason = _validated_code(
            reason_code,
            label="reason_code",
            maximum=64,
            allow_empty=True,
        )
        normalized_request_id = _validated_request_id(
            request_id
        )

        occurred_at_ms = float(self.clock_ms())

        if (
            occurred_at_ms <= 0
            or occurred_at_ms != occurred_at_ms
            or occurred_at_ms in (
                float("inf"),
                float("-inf"),
            )
        ):
            raise ValueError(
                "Security audit timestamp is invalid"
            )

        event = SecurityAuditEvent(
            occurred_at_ms=occurred_at_ms,
            action=normalized_action,
            outcome=normalized_outcome,
            actor_digest=self._digest(
                domain="actor",
                value=actor_identity,
            ),
            resource_type=normalized_resource_type,
            resource_digest=self._digest(
                domain="resource",
                value=resource_identity,
            ),
            reason_code=normalized_reason,
            request_id=normalized_request_id,
            network_digest=self._digest(
                domain="network",
                value=network_identity,
            ),
        )

        return event

    def record(
        self,
        *,
        action: str,
        outcome: str,
        resource_type: str,
        actor_identity: str | None = None,
        resource_identity: str | None = None,
        reason_code: str = "",
        request_id: str | None = None,
        network_identity: str | None = None,
    ) -> bool:
        database = None
        persistence_attempted = False

        try:
            event = self.prepare_event(
                action=action,
                outcome=outcome,
                resource_type=resource_type,
                actor_identity=actor_identity,
                resource_identity=resource_identity,
                reason_code=reason_code,
                request_id=request_id,
                network_identity=network_identity,
            )

            persistence_attempted = True
            database = self.session_factory()
            database.add(event)
            database.commit()

            with self._write_metrics_lock:
                self._write_success_total += 1
                recovered = self._persistence_unavailable
                self._persistence_unavailable = False

            if recovered:
                try:
                    self.logger.info(
                        "AUDIT_PERSISTENCE_RECOVERED"
                    )
                except Exception:
                    pass

            return True
        except Exception:
            if database is not None:
                try:
                    database.rollback()
                except Exception:
                    pass

            try:
                self.logger.warning(
                    "Security audit event could not be persisted"
                )
            except Exception:
                pass

            with self._write_metrics_lock:
                self._write_failure_total += 1

                first_outage = False
                if persistence_attempted:
                    self._persistence_failure_total += 1
                    first_outage = (
                        not self._persistence_unavailable
                    )
                    self._persistence_unavailable = True

            # Emit a transition signal once per outage, not once
            # per failed request. Never include exception text.
            if first_outage:
                try:
                    self.logger.error(
                        "AUDIT_PERSISTENCE_UNAVAILABLE"
                    )
                except Exception:
                    pass

            return False
        finally:
            if database is not None:
                try:
                    database.close()
                except Exception:
                    pass

    def purge_expired(self, *, retention_days: int) -> int:
        """Delete audit events older than the configured boundary."""

        if (
            not isinstance(retention_days, int)
            or isinstance(retention_days, bool)
            or not 30 <= retention_days <= 2555
        ):
            raise SecurityAuditConfigurationError(
                "Security audit retention must be "
                "an integer from 30 to 2555 days"
            )

        database = None

        try:
            now_ms = float(self.clock_ms())

            if (
                now_ms <= 0
                or now_ms != now_ms
                or now_ms in (
                    float("inf"),
                    float("-inf"),
                )
            ):
                raise ValueError(
                    "Security audit timestamp is invalid"
                )

            cutoff_ms = (
                now_ms
                - retention_days * 86_400_000
            )

            database = self.session_factory()
            deleted = (
                database.query(SecurityAuditEvent)
                .filter(
                    SecurityAuditEvent.occurred_at_ms
                    < cutoff_ms
                )
                .delete(synchronize_session=False)
            )
            database.commit()
            return int(deleted)
        except SecurityAuditConfigurationError:
            raise
        except Exception as error:
            if database is not None:
                try:
                    database.rollback()
                except Exception:
                    pass

            try:
                self.logger.error(
                    "Security audit retention cleanup failed"
                )
            except Exception:
                pass

            raise SecurityAuditMaintenanceError(
                "Security audit retention cleanup failed"
            ) from error
        finally:
            if database is not None:
                try:
                    database.close()
                except Exception:
                    pass
