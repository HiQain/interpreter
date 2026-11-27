from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from typing import Callable

from sqlalchemy import or_

from .identity import canonicalize_email
from .models import PasswordResetToken, User


class PasswordResetError(ValueError):
    pass


class PasswordResetTokenInvalid(PasswordResetError):
    pass


class PasswordResetTokenExpired(PasswordResetError):
    pass


class PasswordResetTokenCapacityReached(
    PasswordResetError
):
    pass


class PasswordResetConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class IssuedPasswordReset:
    token: str
    expires_at_ms: float


@dataclass(frozen=True, slots=True)
class PasswordResetResult:
    identity: str
    user_id: int
    auth_version: int


class PasswordResetService:
    """Issues and consumes opaque password-reset tokens.

    Raw tokens carry at least 256 bits of entropy and are never
    stored. The database contains only a keyed HMAC digest.
    """

    def __init__(
        self,
        *,
        session_factory,
        token_secret: str,
        ttl_seconds: int = 30 * 60,
        max_outstanding_tokens: int = 3,
        clock_ms: Callable[[], float] | None = None,
    ):
        secret = str(token_secret or "").encode("utf-8")
        if len(secret) < 32:
            raise PasswordResetConfigurationError(
                "Password reset secret must contain "
                "at least 32 bytes"
            )

        if (
            not isinstance(ttl_seconds, int)
            or isinstance(ttl_seconds, bool)
            or not 60 <= ttl_seconds <= 24 * 60 * 60
        ):
            raise PasswordResetConfigurationError(
                "Password reset TTL must be between "
                "60 seconds and 24 hours"
            )

        if (
            not isinstance(max_outstanding_tokens, int)
            or isinstance(max_outstanding_tokens, bool)
            or not 1 <= max_outstanding_tokens <= 10
        ):
            raise PasswordResetConfigurationError(
                "Outstanding password-reset token limit "
                "must be between 1 and 10"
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
        if (
            not isinstance(token, str)
            or not token.strip()
        ):
            raise PasswordResetTokenInvalid(
                "Password reset token is invalid"
            )

        return hmac.new(
            self.secret,
            token.strip().encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def issue_for_email(
        self,
        email: str,
    ) -> IssuedPasswordReset:
        identity = canonicalize_email(email)
        database = self.session_factory()

        try:
            user = (
                database.query(User)
                .filter(User.email == identity)
                .one_or_none()
            )
            if (
                user is None
                or not user.email_verified
            ):
                raise PasswordResetTokenInvalid(
                    "Password reset account is unavailable"
                )

            now_ms = float(self.clock_ms())

            (
                database.query(PasswordResetToken)
                .filter(
                    PasswordResetToken.user_id == user.id,
                    or_(
                        (
                            PasswordResetToken
                            .consumed_at_ms
                            .is_not(None)
                        ),
                        (
                            PasswordResetToken
                            .expires_at_ms
                            <= now_ms
                        ),
                    ),
                )
                .delete(synchronize_session=False)
            )
            database.flush()

            outstanding = (
                database.query(PasswordResetToken)
                .filter(
                    PasswordResetToken.user_id == user.id,
                    (
                        PasswordResetToken
                        .consumed_at_ms
                        .is_(None)
                    ),
                    PasswordResetToken.expires_at_ms > now_ms,
                )
                .count()
            )

            if (
                outstanding
                >= self.max_outstanding_tokens
            ):
                database.commit()
                raise PasswordResetTokenCapacityReached(
                    "Password reset token capacity reached"
                )

            raw_token = secrets.token_urlsafe(32)
            expires_at_ms = (
                now_ms + self.ttl_seconds * 1000
            )

            database.add(
                PasswordResetToken(
                    user_id=user.id,
                    token_digest=self._digest(raw_token),
                    created_at_ms=now_ms,
                    expires_at_ms=expires_at_ms,
                    consumed_at_ms=None,
                )
            )
            database.commit()

            return IssuedPasswordReset(
                token=raw_token,
                expires_at_ms=expires_at_ms,
            )
        except Exception:
            database.rollback()
            raise
        finally:
            database.close()

    def reset_password(
        self,
        token: str,
        *,
        password_hash_factory: Callable[[], str],
    ) -> str:
        result = self.reset_password_with_session(
            token,
            password_hash_factory=password_hash_factory,
        )
        return result.identity

    def reset_password_with_session(
        self,
        token: str,
        *,
        password_hash_factory: Callable[[], str],
    ) -> PasswordResetResult:
        if not callable(password_hash_factory):
            raise PasswordResetTokenInvalid(
                "Replacement password is unavailable"
            )

        digest = self._digest(token)
        database = self.session_factory()

        try:
            record = (
                database.query(PasswordResetToken)
                .filter(
                    PasswordResetToken.token_digest
                    == digest
                )
                .one_or_none()
            )

            if (
                record is None
                or record.consumed_at_ms is not None
            ):
                raise PasswordResetTokenInvalid(
                    "Password reset token is invalid"
                )

            now_ms = float(self.clock_ms())
            if record.expires_at_ms <= now_ms:
                raise PasswordResetTokenExpired(
                    "Password reset token has expired"
                )

            user = (
                database.query(User)
                .filter(User.id == record.user_id)
                .one_or_none()
            )

            if (
                user is None
                or not user.email_verified
            ):
                raise PasswordResetTokenInvalid(
                    "Password reset token is invalid"
                )

            # Argon2 runs only after the opaque token and account
            # are valid, preventing unauthenticated CPU abuse.
            replacement_hash = password_hash_factory()
            if (
                not isinstance(replacement_hash, str)
                or not replacement_hash.strip()
            ):
                raise PasswordResetTokenInvalid(
                    "Replacement password is unavailable"
                )

            # Claim with one conditional UPDATE. If another request
            # consumed the token after our validation read, exactly one
            # transaction can change NULL to the consumption timestamp.
            claimed = (
                database.query(PasswordResetToken)
                .filter(
                    PasswordResetToken.id == record.id,
                    PasswordResetToken.consumed_at_ms.is_(None),
                    PasswordResetToken.expires_at_ms > now_ms,
                )
                .update(
                    {
                        PasswordResetToken.consumed_at_ms: (
                            now_ms
                        ),
                    },
                    synchronize_session=False,
                )
            )
            if claimed != 1:
                raise PasswordResetTokenInvalid(
                    "Password reset token is invalid"
                )

            # Password replacement, session revocation, and token
            # claim remain in one transaction. The database expression
            # increments from the latest committed value, avoiding a
            # lost update when credential changes overlap.
            identity = canonicalize_email(user.email)
            user_id = int(user.id)
            next_auth_version = int(
                user.auth_version or 0
            ) + 1
            updated_user = (
                database.query(User)
                .filter(User.id == user.id)
                .update(
                    {
                        User.password: replacement_hash,
                        User.auth_version: (
                            User.auth_version + 1
                        ),
                    },
                    synchronize_session=False,
                )
            )
            if updated_user != 1:
                raise PasswordResetTokenInvalid(
                    "Password reset token is invalid"
                )

            # A successful reset invalidates every other reset
            # link for this account.
            (
                database.query(PasswordResetToken)
                .filter(
                    PasswordResetToken.user_id == user.id,
                    PasswordResetToken.id != record.id,
                )
                .delete(synchronize_session=False)
            )

            database.commit()
            return PasswordResetResult(
                identity=identity,
                user_id=user_id,
                auth_version=next_auth_version,
            )
        except PasswordResetError:
            database.rollback()
            raise
        except Exception:
            database.rollback()
            raise
        finally:
            database.close()
