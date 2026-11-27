from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from typing import Callable

from sqlalchemy import or_

from .identity import canonicalize_email
from .models import EmailVerificationToken, User


class EmailVerificationError(ValueError):
    pass


class VerificationTokenInvalid(EmailVerificationError):
    pass


class VerificationTokenExpired(EmailVerificationError):
    pass


class VerificationTokenCapacityReached(
    EmailVerificationError
):
    pass


class VerificationConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class IssuedEmailVerification:
    token: str
    expires_at_ms: float


class EmailVerificationService:
    """Issues and consumes opaque email-ownership tokens.

    Tokens carry at least 256 bits of entropy. Only an HMAC digest
    is stored, so a database read cannot reveal a usable token.
    """

    def __init__(
        self,
        *,
        session_factory,
        token_secret: str,
        ttl_seconds: int = 24 * 60 * 60,
        max_outstanding_tokens: int = 6,
        clock_ms: Callable[[], float] | None = None,
    ):
        secret = str(token_secret or "").encode("utf-8")
        if len(secret) < 32:
            raise VerificationConfigurationError(
                "Email verification secret must contain "
                "at least 32 bytes"
            )
        if not isinstance(ttl_seconds, int) or not (
            1 <= ttl_seconds <= 7 * 24 * 60 * 60
        ):
            raise VerificationConfigurationError(
                "Email verification TTL must be between "
                "1 second and 7 days"
            )
        if (
            not isinstance(max_outstanding_tokens, int)
            or isinstance(max_outstanding_tokens, bool)
            or not 2 <= max_outstanding_tokens <= 20
        ):
            raise VerificationConfigurationError(
                "Outstanding verification-token limit "
                "must be between 2 and 20"
            )

        self.session_factory = session_factory
        self.secret = secret
        self.ttl_seconds = ttl_seconds
        self.max_outstanding_tokens = (
            max_outstanding_tokens
        )
        self.clock_ms = clock_ms or (
            lambda: time.time() * 1000
        )

    def _digest(self, token: str) -> str:
        if not isinstance(token, str) or not token.strip():
            raise VerificationTokenInvalid(
                "Verification token is invalid"
            )
        return hmac.new(
            self.secret,
            token.strip().encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def issue_for_email(
        self,
        email: str,
    ) -> IssuedEmailVerification:
        identity = canonicalize_email(email)
        database = self.session_factory()

        try:
            user = (
                database.query(User)
                .filter(User.email == identity)
                .one_or_none()
            )
            if user is None:
                raise VerificationTokenInvalid(
                    "Verification account is unavailable"
                )

            now_ms = float(self.clock_ms())

            # Remove records which can no longer prove ownership.
            # Valid outstanding links remain usable, so an attacker
            # cannot invalidate the victim's email merely by asking
            # for another resend.
            (
                database.query(EmailVerificationToken)
                .filter(
                    EmailVerificationToken.user_id == user.id,
                    or_(
                        (
                            EmailVerificationToken
                            .consumed_at_ms
                            .is_not(None)
                        ),
                        (
                            EmailVerificationToken
                            .expires_at_ms
                            <= now_ms
                        ),
                    ),
                )
                .delete(synchronize_session=False)
            )
            database.flush()

            outstanding = (
                database.query(EmailVerificationToken)
                .filter(
                    EmailVerificationToken.user_id == user.id,
                    (
                        EmailVerificationToken
                        .consumed_at_ms
                        .is_(None)
                    ),
                    EmailVerificationToken.expires_at_ms > now_ms,
                )
                .count()
            )
            if outstanding >= self.max_outstanding_tokens:
                # Persist safe cleanup even though no new token is
                # issued. The public route keeps this outcome neutral.
                database.commit()
                raise VerificationTokenCapacityReached(
                    "Verification token capacity reached"
                )

            raw_token = secrets.token_urlsafe(32)
            expires_at_ms = (
                now_ms + self.ttl_seconds * 1000
            )

            database.add(
                EmailVerificationToken(
                    user_id=user.id,
                    token_digest=self._digest(raw_token),
                    created_at_ms=now_ms,
                    expires_at_ms=expires_at_ms,
                    consumed_at_ms=None,
                )
            )
            database.commit()

            return IssuedEmailVerification(
                token=raw_token,
                expires_at_ms=expires_at_ms,
            )
        except Exception:
            database.rollback()
            raise
        finally:
            database.close()

    def verify(
        self,
        token: str,
        *,
        password_hash_factory: Callable[[], str],
    ) -> str:
        if not callable(password_hash_factory):
            raise VerificationTokenInvalid(
                "Verification password is unavailable"
            )

        digest = self._digest(token)
        database = self.session_factory()

        try:
            record = (
                database.query(EmailVerificationToken)
                .filter(
                    EmailVerificationToken.token_digest
                    == digest
                )
                .one_or_none()
            )
            if (
                record is None
                or record.consumed_at_ms is not None
            ):
                raise VerificationTokenInvalid(
                    "Verification token is invalid"
                )

            now_ms = float(self.clock_ms())
            if record.expires_at_ms <= now_ms:
                raise VerificationTokenExpired(
                    "Verification token has expired"
                )

            user = (
                database.query(User)
                .filter(User.id == record.user_id)
                .one_or_none()
            )
            if user is None:
                raise VerificationTokenInvalid(
                    "Verification token is invalid"
                )

            # Hash only after the opaque token and account have
            # been validated. This avoids giving arbitrary callers an
            # unauthenticated Argon2 CPU-amplification endpoint.
            replacement_hash = password_hash_factory()
            if (
                not isinstance(replacement_hash, str)
                or not replacement_hash.strip()
            ):
                raise VerificationTokenInvalid(
                    "Verification password is unavailable"
                )

            # Claim with one conditional UPDATE. If another request
            # consumed or deleted the token after our validation read,
            # exactly one transaction can change NULL to the timestamp.
            claimed = (
                database.query(EmailVerificationToken)
                .filter(
                    EmailVerificationToken.id == record.id,
                    (
                        EmailVerificationToken
                        .consumed_at_ms
                        .is_(None)
                    ),
                    EmailVerificationToken.expires_at_ms > now_ms,
                )
                .update(
                    {
                        EmailVerificationToken.consumed_at_ms: (
                            now_ms
                        ),
                    },
                    synchronize_session=False,
                )
            )
            if claimed != 1:
                raise VerificationTokenInvalid(
                    "Verification token is invalid"
                )

            # Password replacement, ownership verification, and token
            # claim share one transaction. A failed commit preserves
            # the previous password and unverified account state.
            identity = canonicalize_email(user.email)
            user.password = replacement_hash
            user.email_verified = True
            user.email_verified_at_ms = now_ms

            # Invalidate every other token for this account.
            (
                database.query(EmailVerificationToken)
                .filter(
                    EmailVerificationToken.user_id == user.id,
                    EmailVerificationToken.id != record.id,
                )
                .delete(synchronize_session=False)
            )

            database.commit()
            return identity
        except EmailVerificationError:
            database.rollback()
            raise
        except Exception:
            database.rollback()
            raise
        finally:
            database.close()
