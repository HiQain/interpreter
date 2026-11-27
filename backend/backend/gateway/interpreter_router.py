from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Callable

from fastapi import APIRouter, Query, WebSocket
import jwt
from jwt.exceptions import PyJWTError as JWTError

from .audit import AUDIT_LOG, AuditAction, AuditOutcome
from .auth import (
    ALGORITHM,
    SECRET_KEY,
    read_auth_version_claim,
)
from .database import SessionLocal
from .identity import canonicalize_email
from .consultation_access import ConsultationAccessAuthorizer
from .interpreter_connections import ConnectionRegistryError
from .interpreter_protocol import (
    InterpreterProtocolError,
    InterpreterWebSocketProtocol,
)
from .models import User
from .trusted_vocabulary import TrustedASRVocabularyResolver
from .websocket_ticket import (
    WebSocketTicketInvalid,
    WebSocketTicketUnavailable,
)
from .websocket_ticket_runtime import (
    websocket_ticket_authenticator,
)
from .websocket_session_registry import (
    active_websocket_sessions,
)


POLICY_VIOLATION = 1008
INTERNAL_ERROR = 1011


class InterpreterAuthenticationError(RuntimeError):
    pass


class InterpreterTokenAuthenticator:
    def __init__(
        self,
        *,
        session_factory: Callable = SessionLocal,
        secret_key: str = SECRET_KEY,
        algorithm: str = ALGORITHM,
    ):
        self.session_factory = session_factory
        self.secret_key = secret_key
        self.algorithm = algorithm

    async def authenticate(self, token: str) -> str:
        return await asyncio.to_thread(
            self._authenticate_sync,
            token,
        )

    def _authenticate_sync(self, token: str) -> str:
        if not token or not token.strip():
            raise InterpreterAuthenticationError(
                "Authentication token is required"
            )

        try:
            payload = jwt.decode(
                token,
                self.secret_key,
                algorithms=[self.algorithm],
            )
        except JWTError as error:
            raise InterpreterAuthenticationError(
                "Invalid or expired authentication token"
            ) from error

        email = canonicalize_email(payload.get("sub"))
        try:
            token_auth_version = read_auth_version_claim(
                payload
            )
        except ValueError as error:
            raise InterpreterAuthenticationError(
                "Invalid or expired authentication token"
            ) from error

        if not email:
            raise InterpreterAuthenticationError(
                "Authentication token has no subject"
            )

        database = self.session_factory()
        try:
            user = (
                database.query(User)
                .filter(User.email == email)
                .first()
            )
        finally:
            database.close()

        if user is None:
            raise InterpreterAuthenticationError(
                "Authenticated user no longer exists"
            )

        if token_auth_version != int(
            user.auth_version or 0
        ):
            raise InterpreterAuthenticationError(
                "Invalid or expired authentication token"
            )

        return canonicalize_email(user.email)


@dataclass(slots=True)
class InterpreterWebSocketEndpoint:
    protocol: InterpreterWebSocketProtocol
    authenticator: object
    authorizer: object | None = None
    vocabulary_resolver: object | None = None
    audit: object = AUDIT_LOG
    session_registry: object = active_websocket_sessions

    async def handle(
        self,
        *,
        websocket,
        token: str,
        consultation_id: str,
        role: str,
        language: str,
    ):
        try:
            session = None
            if getattr(
                self.authenticator,
                "uses_websocket_ticket_bindings",
                False,
            ):
                if callable(
                    getattr(
                        type(self.authenticator),
                        "authenticate_session",
                        None,
                    )
                ):
                    session = (
                        await self.authenticator.authenticate_session(
                            token,
                            purpose="interpreter",
                            consultation_id=consultation_id,
                            role=role,
                            language=language,
                        )
                    )
                    participant_id = session.identity
                else:
                    participant_id = (
                        await self.authenticator.authenticate(
                            token,
                            purpose="interpreter",
                            consultation_id=consultation_id,
                            role=role,
                            language=language,
                        )
                    )
            else:
                # Dependency-injected legacy test doubles remain usable;
                # production always consumes a bound one-time ticket.
                participant_id = (
                    await self.authenticator.authenticate(token)
                )
        except (
            InterpreterAuthenticationError,
            WebSocketTicketInvalid,
        ):
            self._audit(
                AuditOutcome.DENIED,
                consultation_id,
                None,
                "authentication rejected",
            )
            await self._safe_close(
                websocket,
                POLICY_VIOLATION,
            )
            return
        except WebSocketTicketUnavailable:
            self._audit(
                AuditOutcome.ERROR,
                consultation_id,
                None,
                "ticket service unavailable",
            )
            await self._safe_close(
                websocket,
                INTERNAL_ERROR,
            )
            return
        except Exception:
            self._audit(
                AuditOutcome.ERROR,
                consultation_id,
                None,
                "authentication failed",
            )
            await self._safe_close(
                websocket,
                INTERNAL_ERROR,
            )
            return

        if self.authorizer is not None:
            try:
                allowed = await self.authorizer.authorize(
                    participant_id=participant_id,
                    room_id=consultation_id,
                    role=role,
                )
            except Exception:
                self._audit(
                    AuditOutcome.ERROR,
                    consultation_id,
                    participant_id,
                    "authorization check failed",
                )
                await self._safe_close(
                    websocket,
                    INTERNAL_ERROR,
                )
                return

            if not allowed:
                self._audit(
                    AuditOutcome.DENIED,
                    consultation_id,
                    participant_id,
                    "not assigned to this consultation",
                )
                await self._safe_close(
                    websocket,
                    POLICY_VIOLATION,
                )
                return

        trusted_asr_vocabulary = None
        if self.vocabulary_resolver is not None:
            try:
                trusted_asr_vocabulary = (
                    await self.vocabulary_resolver.resolve(
                        participant_id=participant_id,
                        consultation_id=consultation_id,
                        role=role,
                        language=language,
                    )
                )
            except Exception:
                # Vocabulary improves accuracy but must never prevent
                # an otherwise authorized medical call. Failure is
                # closed: no client hints become trusted instead.
                trusted_asr_vocabulary = ()

        if session is not None:
            registered = await self.session_registry.register(
                session,
                websocket,
            )
            if not registered:
                return

        self._audit(
            AuditOutcome.ALLOWED,
            consultation_id,
            participant_id,
        )

        serve_options = {
            "websocket": websocket,
            "authenticated_participant_id": participant_id,
            "consultation_id": consultation_id,
            "role": role,
            "language": language,
        }
        if self.vocabulary_resolver is not None:
            serve_options["trusted_asr_vocabulary"] = (
                trusted_asr_vocabulary
            )

        try:
            try:
                await self.protocol.serve(**serve_options)
            except (
                InterpreterProtocolError,
                ConnectionRegistryError,
                ValueError,
            ) as error:
                await self._safe_error(
                    websocket,
                    code=POLICY_VIOLATION,
                    detail=str(error),
                )
            except Exception:
                await self._safe_error(
                    websocket,
                    code=INTERNAL_ERROR,
                    detail="Interpreter service unavailable",
                )
        finally:
            if session is not None:
                await self.session_registry.unregister(
                    session,
                    websocket,
                )

    def _audit(
        self,
        outcome: AuditOutcome,
        consultation_id: str,
        participant_id: str | None,
        reason: str = "",
    ) -> None:
        self.audit.record(
            action=AuditAction.INTERPRETER_JOIN,
            outcome=outcome,
            consultation_id=consultation_id,
            participant_id=participant_id,
            reason=reason,
        )

    @staticmethod
    async def _safe_error(
        websocket,
        *,
        code: int,
        detail: str,
    ):
        try:
            await websocket.send_json({
                "type": "interpreter.error",
                "code": code,
                "detail": detail,
            })
        except Exception:
            pass
        await InterpreterWebSocketEndpoint._safe_close(
            websocket,
            code,
        )

    @staticmethod
    async def _safe_close(websocket, code: int):
        try:
            await websocket.close(code=code)
        except Exception:
            pass


def create_interpreter_router(
    *,
    application,
    authenticator: object | None = None,
    authorizer: object | None = None,
    vocabulary_resolver: object | None = None,
) -> APIRouter:
    router = APIRouter()
    outbox_mode = os.environ.get(
        "MEDUNO_CLINICAL_OUTBOX_ENABLED", "false"
    ).strip().lower()
    if outbox_mode not in {"true", "false"}:
        raise ValueError("MEDUNO_CLINICAL_OUTBOX_ENABLED must be true or false")
    # Deliberate opt-in: do NOT turn this on before applying the verified
    # outbox migration to the selected gateway PostgreSQL database.
    if outbox_mode == "true":
        from .clinical_failure_outbox import ClinicalFailureOutboxStore
        failure_outbox = ClinicalFailureOutboxStore()
    else:
        failure_outbox = None

    endpoint = InterpreterWebSocketEndpoint(
        protocol=InterpreterWebSocketProtocol(
            adapter=application.adapter,
            failure_outbox=failure_outbox,
        ),
        authenticator=(
            authenticator or websocket_ticket_authenticator
        ),
        authorizer=(
            ConsultationAccessAuthorizer()
            if authorizer is None
            else authorizer
        ),
        vocabulary_resolver=(
            TrustedASRVocabularyResolver()
            if vocabulary_resolver is None
            else vocabulary_resolver
        ),
    )

    @router.websocket("/ws/interpreter/v2")
    async def interpreter_v2(
        websocket: WebSocket,
        ticket: str = Query(...),
        consultation_id: str = Query(...),
        role: str = Query(...),
        language: str = Query(...),
    ):
        await endpoint.handle(
            websocket=websocket,
            token=ticket,
            consultation_id=consultation_id,
            role=role,
            language=language,
        )

    return router
