from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import secrets
from typing import Mapping

from .websocket_session_registry import (
    AuthenticatedWebSocketSession,
)


TICKET_KEY_PREFIX = "meduno:ws-ticket:v1:"
DEFAULT_TICKET_TTL_SECONDS = 30
MINIMUM_SECRET_BYTES = 32
ALLOWED_PURPOSES = frozenset({
    "signaling",
    "interpreter",
})


class WebSocketTicketError(RuntimeError):
    pass


class WebSocketTicketInvalid(WebSocketTicketError):
    pass


class WebSocketTicketUnavailable(WebSocketTicketError):
    pass


@dataclass(frozen=True, slots=True)
class WebSocketTicketSettings:
    environment: str
    key_secret: str
    ttl_seconds: int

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
            environment.get("MEDUNO_WS_TICKET_SECRET")
            or ""
        ).strip()

        if mode in {"production", "prod"} and not configured:
            raise ValueError(
                "Production requires "
                "MEDUNO_WS_TICKET_SECRET"
            )

        fallback = str(fallback_secret or "").strip()

        if configured:
            secret = configured

            if (
                fallback
                and hmac.compare_digest(secret, fallback)
            ):
                raise ValueError(
                    "WebSocket ticket secret must differ "
                    "from the JWT secret"
                )
        else:
            if len(fallback.encode("utf-8")) < 32:
                raise ValueError(
                    "Development WebSocket tickets require "
                    "a secure fallback secret"
                )

            # Development remains stable across workers without
            # reusing the JWT key directly as ticket HMAC material.
            secret = hmac.new(
                fallback.encode("utf-8"),
                b"meduno:websocket-ticket:key:v1",
                hashlib.sha256,
            ).hexdigest()

        if len(secret.encode("utf-8")) < MINIMUM_SECRET_BYTES:
            raise ValueError(
                "WebSocket ticket secret must contain at least "
                "32 UTF-8 bytes"
            )

        raw_ttl = environment.get(
            "MEDUNO_WS_TICKET_TTL_SECONDS",
            str(DEFAULT_TICKET_TTL_SECONDS),
        )

        try:
            ttl = int(str(raw_ttl).strip())
        except (TypeError, ValueError) as error:
            raise ValueError(
                "MEDUNO_WS_TICKET_TTL_SECONDS "
                "must be an integer"
            ) from error

        if (
            isinstance(raw_ttl, bool)
            or not 5 <= ttl <= 60
        ):
            raise ValueError(
                "MEDUNO_WS_TICKET_TTL_SECONDS "
                "must be between 5 and 60"
            )

        return cls(
            environment=mode,
            key_secret=secret,
            ttl_seconds=ttl,
        )


@dataclass(frozen=True, slots=True)
class WebSocketTicketGrant:
    user_id: int
    auth_version: int
    purpose: str
    consultation_id: str
    role: str
    language: str


class WebSocketTicketAuthenticator:
    """Consume a ticket and resolve its current verified account."""

    uses_websocket_ticket_bindings = True

    def __init__(self, *, service, session_factory):
        if service is None:
            raise ValueError(
                "WebSocket ticket service is required"
            )
        if not callable(session_factory):
            raise ValueError(
                "WebSocket ticket session factory is required"
            )

        self.service = service
        self.session_factory = session_factory

    async def authenticate_session(
        self,
        ticket: str,
        *,
        purpose: str,
        consultation_id: str,
        role: str = "",
        language: str = "",
    ) -> AuthenticatedWebSocketSession:
        return await asyncio.to_thread(
            self._authenticate_session_sync,
            ticket,
            purpose,
            consultation_id,
            role,
            language,
        )

    async def authenticate(
        self,
        ticket: str,
        *,
        purpose: str,
        consultation_id: str,
        role: str = "",
        language: str = "",
    ) -> str:
        session = await self.authenticate_session(
            ticket,
            purpose=purpose,
            consultation_id=consultation_id,
            role=role,
            language=language,
        )
        return session.identity

    def _authenticate_session_sync(
        self,
        ticket: str,
        purpose: str,
        consultation_id: str,
        role: str,
        language: str,
    ) -> AuthenticatedWebSocketSession:
        from .identity import canonicalize_email
        from .models import User

        grant = self.service.consume(
            ticket,
            purpose=purpose,
            consultation_id=consultation_id,
            role=role,
            language=language,
        )

        database = self.session_factory()
        try:
            user = (
                database.query(User)
                .filter(User.id == grant.user_id)
                .first()
            )
        finally:
            database.close()

        if (
            user is None
            or not bool(user.email_verified)
            or int(user.auth_version or 0)
            != grant.auth_version
        ):
            raise WebSocketTicketInvalid(
                "WebSocket ticket is invalid"
            )

        identity = canonicalize_email(user.email)
        if not identity:
            raise WebSocketTicketInvalid(
                "WebSocket ticket is invalid"
            )

        return AuthenticatedWebSocketSession(
            identity=identity,
            user_id=int(user.id),
            auth_version=grant.auth_version,
        )


class WebSocketTicketService:
    """Issue and atomically consume short-lived WebSocket grants.

    The browser receives a high-entropy opaque ticket. Redis stores only
    its keyed digest, never the raw credential. GETDEL makes consumption
    single-use even when multiple workers receive the same ticket at the
    same time.
    """

    def __init__(
        self,
        *,
        client,
        key_secret: str,
        ttl_seconds: int = DEFAULT_TICKET_TTL_SECONDS,
    ):
        secret = str(key_secret or "").encode("utf-8")

        if len(secret) < MINIMUM_SECRET_BYTES:
            raise ValueError(
                "WebSocket ticket secret must contain at least "
                "32 UTF-8 bytes"
            )

        if (
            not isinstance(ttl_seconds, int)
            or isinstance(ttl_seconds, bool)
            or not 5 <= ttl_seconds <= 60
        ):
            raise ValueError(
                "WebSocket ticket TTL must be between 5 and 60 seconds"
            )

        if client is None:
            raise ValueError("WebSocket ticket Redis client is required")

        self.client = client
        self.key_secret = secret
        self.ttl_seconds = ttl_seconds

    def _digest(self, ticket: str) -> str:
        if not isinstance(ticket, str) or not ticket.strip():
            raise WebSocketTicketInvalid(
                "WebSocket ticket is invalid"
            )

        return hmac.new(
            self.key_secret,
            (
                "meduno:websocket-ticket:v1:"
                + ticket.strip()
            ).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def _key(self, ticket: str) -> str:
        return TICKET_KEY_PREFIX + self._digest(ticket)

    @staticmethod
    def _normalise_text(
        value,
        *,
        field: str,
        maximum: int,
        required: bool = True,
    ) -> str:
        if value is None and not required:
            return ""

        if not isinstance(value, str):
            raise ValueError(f"{field} must be a string")

        normalised = value.strip()
        if required and not normalised:
            raise ValueError(f"{field} is required")
        if len(normalised) > maximum:
            raise ValueError(f"{field} is too long")
        if any(ord(character) < 32 for character in normalised):
            raise ValueError(
                f"{field} contains control characters"
            )

        return normalised

    @classmethod
    def _grant(
        cls,
        *,
        user_id,
        auth_version,
        purpose,
        consultation_id,
        role="",
        language="",
    ) -> WebSocketTicketGrant:
        if (
            not isinstance(user_id, int)
            or isinstance(user_id, bool)
            or user_id <= 0
        ):
            raise ValueError("user_id must be a positive integer")

        if (
            not isinstance(auth_version, int)
            or isinstance(auth_version, bool)
            or auth_version < 0
        ):
            raise ValueError(
                "auth_version must be a non-negative integer"
            )

        normalised_purpose = cls._normalise_text(
            purpose,
            field="purpose",
            maximum=32,
        ).lower()

        if normalised_purpose not in ALLOWED_PURPOSES:
            raise ValueError(
                "Unsupported WebSocket ticket purpose"
            )

        normalised_consultation = cls._normalise_text(
            consultation_id,
            field="consultation_id",
            maximum=128,
        )

        normalised_role = cls._normalise_text(
            role,
            field="role",
            maximum=32,
            required=False,
        ).lower()

        normalised_language = cls._normalise_text(
            language,
            field="language",
            maximum=32,
            required=False,
        ).lower()

        if normalised_purpose == "signaling":
            if normalised_role or normalised_language:
                raise ValueError(
                    "Signaling tickets cannot carry interpreter fields"
                )
        else:
            if normalised_role not in {"patient", "doctor"}:
                raise ValueError(
                    "Interpreter ticket role must be patient or doctor"
                )
            if not normalised_language:
                raise ValueError(
                    "Interpreter ticket language is required"
                )

        return WebSocketTicketGrant(
            user_id=user_id,
            auth_version=auth_version,
            purpose=normalised_purpose,
            consultation_id=normalised_consultation,
            role=normalised_role,
            language=normalised_language,
        )

    @staticmethod
    def _serialise(grant: WebSocketTicketGrant) -> str:
        return json.dumps(
            {
                "user_id": grant.user_id,
                "auth_version": grant.auth_version,
                "purpose": grant.purpose,
                "consultation_id": grant.consultation_id,
                "role": grant.role,
                "language": grant.language,
            },
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def _deserialise(cls, raw) -> WebSocketTicketGrant:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")

        try:
            payload = json.loads(raw)
        except (TypeError, ValueError, UnicodeDecodeError) as error:
            raise WebSocketTicketInvalid(
                "WebSocket ticket is invalid"
            ) from error

        if not isinstance(payload, Mapping):
            raise WebSocketTicketInvalid(
                "WebSocket ticket is invalid"
            )

        try:
            return cls._grant(
                user_id=payload.get("user_id"),
                auth_version=payload.get("auth_version"),
                purpose=payload.get("purpose"),
                consultation_id=payload.get(
                    "consultation_id"
                ),
                role=payload.get("role", ""),
                language=payload.get("language", ""),
            )
        except ValueError as error:
            raise WebSocketTicketInvalid(
                "WebSocket ticket is invalid"
            ) from error

    def issue(
        self,
        *,
        user_id: int,
        auth_version: int,
        purpose: str,
        consultation_id: str,
        role: str = "",
        language: str = "",
    ) -> str:
        grant = self._grant(
            user_id=user_id,
            auth_version=auth_version,
            purpose=purpose,
            consultation_id=consultation_id,
            role=role,
            language=language,
        )
        payload = self._serialise(grant)

        try:
            for _ in range(3):
                ticket = secrets.token_urlsafe(32)
                created = self.client.set(
                    self._key(ticket),
                    payload,
                    ex=self.ttl_seconds,
                    nx=True,
                )
                if created:
                    return ticket
        except Exception as error:
            raise WebSocketTicketUnavailable(
                "WebSocket ticket service is unavailable"
            ) from error

        raise WebSocketTicketUnavailable(
            "WebSocket ticket could not be issued"
        )

    def consume(
        self,
        ticket: str,
        *,
        purpose: str,
        consultation_id: str,
        role: str = "",
        language: str = "",
    ) -> WebSocketTicketGrant:
        # Validate the requested binding before touching Redis.
        expected = self._grant(
            user_id=1,
            auth_version=0,
            purpose=purpose,
            consultation_id=consultation_id,
            role=role,
            language=language,
        )

        try:
            raw = self.client.getdel(self._key(ticket))
        except WebSocketTicketInvalid:
            raise
        except Exception as error:
            raise WebSocketTicketUnavailable(
                "WebSocket ticket service is unavailable"
            ) from error

        if raw is None:
            raise WebSocketTicketInvalid(
                "WebSocket ticket is invalid"
            )

        grant = self._deserialise(raw)

        if (
            grant.purpose != expected.purpose
            or grant.consultation_id
            != expected.consultation_id
            or grant.role != expected.role
            or grant.language != expected.language
        ):
            raise WebSocketTicketInvalid(
                "WebSocket ticket is invalid"
            )

        return grant
