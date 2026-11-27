import asyncio
from fastapi import FastAPI, Depends, HTTPException, Request
from typing import Literal
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from pydantic import (
    BaseModel,
    EmailStr,
    field_validator,
)
import logging
import time
import redis

from gateway.database import engine, Base, SessionLocal
from gateway.models import User
from gateway.identity import (
    DisplayNamePolicyError,
    canonicalize_email,
    validate_display_name,
)
from gateway.auth import (
    ALGORITHM,
    SECRET_KEY,
    PasswordPolicyError,
    create_access_token,
    hash_password,
    read_auth_version_claim,
    validate_new_password,
    verify_password,
)
from gateway.consultation_access import (
    ConsultationAccessAuthorizer,
    ConsultationDirectory,
)
from gateway.settings import GATEWAY_SETTINGS
from gateway.rate_limit import (
    AuthenticationRateLimitSettings,
    RateLimitRule,
    RateLimitUnavailable,
    RedisRateLimiter,
)
from gateway.transcript_archive import (
    TranscriptAccessDenied,
    TranscriptArchive,
)
from gateway.email_verification import (
    EmailVerificationService,
    VerificationTokenCapacityReached,
    VerificationTokenExpired,
    VerificationTokenInvalid,
)
from gateway.email_verification_delivery import (
    DisabledEmailVerificationSender,
    EmailVerificationDeliveryError,
    EmailVerificationDeliverySettings,
    SMTPEmailVerificationSender,
)
from gateway.password_reset import (
    PasswordResetService,
    PasswordResetTokenCapacityReached,
    PasswordResetTokenExpired,
    PasswordResetTokenInvalid,
)
from gateway.password_reset_delivery import (
    DisabledPasswordChangedNotificationSender,
    DisabledPasswordResetSender,
    PasswordResetDeliveryError,
    PasswordResetDeliverySettings,
    SMTPPasswordChangedNotificationSender,
    SMTPPasswordResetSender,
)
from gateway.websocket_ticket import (
    WebSocketTicketUnavailable,
)
from gateway.websocket_ticket_rate_limit import (
    WebSocketTicketRateLimitSettings,
)
from gateway.websocket_ticket_runtime import (
    WEBSOCKET_TICKET_SETTINGS,
    websocket_ticket_service,
)
from gateway.websocket_session_registry import (
    active_websocket_sessions,
)
from gateway.audit import AUDIT_LOG
from gateway.security_audit_runtime import (
    security_audit_log,
)
from gateway.interpreter_integration import install_interpreter_gateway

import jwt
from jwt.exceptions import PyJWTError as JWTError


LOGGER = logging.getLogger(__name__)


# =============================
# FastAPI App
# =============================
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

from gateway.webrtc_signaling import router as webrtc_router
app.include_router(webrtc_router)

interpreter_integration = install_interpreter_gateway(app)

# ✅ CORS allow UI dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(GATEWAY_SETTINGS.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================
# Database Setup
# =============================
Base.metadata.create_all(bind=engine)

# Existing signaling and interpreter routers retain the same AUDIT_LOG
# object, so attaching once activates durable persistence for both.
AUDIT_LOG.attach_durable_writer(security_audit_log)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# =============================
# Redis Health
# =============================
AUTH_RATE_LIMIT_SETTINGS = (
    AuthenticationRateLimitSettings.from_env()
)

redis_health_client = redis.Redis.from_url(
    GATEWAY_SETTINGS.redis_url,
    decode_responses=True,
    socket_connect_timeout=(
        AUTH_RATE_LIMIT_SETTINGS.redis_timeout_seconds
    ),
    socket_timeout=(
        AUTH_RATE_LIMIT_SETTINGS.redis_timeout_seconds
    ),
)
auth_rate_limit_client = redis.Redis.from_url(
    GATEWAY_SETTINGS.redis_url,
    decode_responses=True,
    socket_connect_timeout=(
        AUTH_RATE_LIMIT_SETTINGS.redis_timeout_seconds
    ),
    socket_timeout=(
        AUTH_RATE_LIMIT_SETTINGS.redis_timeout_seconds
    ),
)
auth_rate_limiter = RedisRateLimiter(
    client=auth_rate_limit_client,
    key_secret=SECRET_KEY,
)

websocket_ticket_authorizer = ConsultationAccessAuthorizer()

EMAIL_VERIFICATION_SETTINGS = (
    EmailVerificationDeliverySettings.from_env()
)

if EMAIL_VERIFICATION_SETTINGS.enabled:
    email_verification_service = EmailVerificationService(
        session_factory=SessionLocal,
        token_secret=(
            EMAIL_VERIFICATION_SETTINGS.token_secret
        ),
        ttl_seconds=(
            EMAIL_VERIFICATION_SETTINGS
            .token_ttl_seconds
        ),
    )
    email_verification_sender = (
        SMTPEmailVerificationSender(
            settings=EMAIL_VERIFICATION_SETTINGS,
        )
    )
else:
    # Development keeps the existing local workflow usable without
    # pretending that production can run without email ownership proof.
    email_verification_service = None
    email_verification_sender = (
        DisabledEmailVerificationSender()
    )

PASSWORD_RESET_SETTINGS = (
    PasswordResetDeliverySettings.from_env()
)

if PASSWORD_RESET_SETTINGS.enabled:
    password_reset_service = PasswordResetService(
        session_factory=SessionLocal,
        token_secret=PASSWORD_RESET_SETTINGS.token_secret,
        ttl_seconds=(
            PASSWORD_RESET_SETTINGS.token_ttl_seconds
        ),
    )
    password_reset_sender = SMTPPasswordResetSender(
        settings=PASSWORD_RESET_SETTINGS,
    )
    password_changed_notification_sender = (
        SMTPPasswordChangedNotificationSender(
            settings=PASSWORD_RESET_SETTINGS,
        )
    )
else:
    password_reset_service = None
    password_reset_sender = DisabledPasswordResetSender()
    password_changed_notification_sender = (
        DisabledPasswordChangedNotificationSender()
    )

@app.get("/")
def root():
    return {"message": "Meduno Gateway Running 🚀"}

@app.get("/health/redis")
def redis_health():
    try:
        redis_health_client.ping()
        return {"redis": "connected"}
    except Exception as error:
        # Connection errors may contain internal hostnames, ports,
        # credentials or infrastructure details. Keep those out of
        # the public health response and log only the exception type.
        LOGGER.error(
            "Redis health check failed (%s)",
            type(error).__name__,
        )
        return {"redis": "error"}

# =============================
# Auth Setup
# =============================
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")


class WebSocketTicketRequestSchema(BaseModel):
    purpose: Literal["signaling", "interpreter"]
    consultation_id: str
    role: Literal["patient", "doctor"] | None = None
    language: str | None = None

    @field_validator("consultation_id")
    @classmethod
    def validate_consultation_id(cls, value):
        normalised = str(value or "").strip()
        if not normalised or len(normalised) > 128:
            raise ValueError(
                "Valid consultation_id is required"
            )
        if any(ord(character) < 32 for character in normalised):
            raise ValueError(
                "consultation_id contains control characters"
            )
        return normalised

    @field_validator("language")
    @classmethod
    def validate_language(cls, value):
        if value is None:
            return None
        normalised = str(value).strip().lower()
        if (
            not normalised
            or len(normalised) > 32
            or any(
                ord(character) < 32
                for character in normalised
            )
        ):
            raise ValueError("Valid language is required")
        return normalised


class SignupSchema(BaseModel):
    email: EmailStr
    name: str
    password: str

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):
        try:
            return validate_display_name(value)
        except DisplayNamePolicyError as error:
            raise ValueError(str(error)) from error

    @field_validator("password")
    @classmethod
    def validate_password(cls, value):
        try:
            return validate_new_password(value)
        except PasswordPolicyError as error:
            raise ValueError(str(error)) from error


class EmailVerificationConfirmSchema(BaseModel):
    token: str
    new_password: str

    @field_validator("new_password")
    @classmethod
    def validate_new_account_password(cls, value):
        try:
            return validate_new_password(value)
        except PasswordPolicyError as error:
            raise ValueError(str(error)) from error


class EmailVerificationResendSchema(BaseModel):
    email: EmailStr


class PasswordResetRequestSchema(BaseModel):
    email: EmailStr


class PasswordResetConfirmSchema(BaseModel):
    token: str
    new_password: str

    @field_validator("new_password")
    @classmethod
    def validate_replacement_password(cls, value):
        try:
            return validate_new_password(value)
        except PasswordPolicyError as error:
            raise ValueError(str(error)) from error


PASSWORD_RESET_NEUTRAL_MESSAGE = (
    "If the address can receive email, a password reset "
    "link has been sent"
)


EMAIL_VERIFICATION_NEUTRAL_MESSAGE = (
    "If the address can receive email, a verification "
    "link has been sent"
)


# Unknown accounts still perform one Argon2 verification. This reduces
# the response-time difference between an absent account and a wrong
# password for a real account.
_DUMMY_PASSWORD_HASH = hash_password(
    "MEDUNO timing equalization value - never an account password"
)


def _send_email_verification(
    *,
    email: str,
    name: str,
) -> None:
    service = email_verification_service
    if service is None:
        raise EmailVerificationDeliveryError(
            "Email verification is not configured"
        )

    try:
        issued = service.issue_for_email(email)
    except VerificationTokenCapacityReached:
        # Keep the public response neutral and preserve every valid
        # outstanding link. Redis normally prevents reaching this
        # database-level safety cap.
        LOGGER.warning(
            "Verification email suppressed at token capacity"
        )
        return

    email_verification_sender.send(
        recipient=email,
        recipient_name=name,
        token=issued.token,
    )


def _send_password_reset(*, email: str) -> None:
    service = password_reset_service
    if service is None:
        raise PasswordResetDeliveryError(
            "Password reset is not configured"
        )

    issued = service.issue_for_email(email)
    password_reset_sender.send(
        recipient=email,
        token=issued.token,
    )


def _security_audit_event(
    *,
    action: str,
    outcome: str,
    resource_type: str,
    actor_identity: str | None = None,
    resource_identity: str | None = None,
    reason_code: str = "",
    request: Request | None = None,
) -> bool:
    """Return whether the bounded security event was persisted."""

    network_identity = None

    if request is not None:
        try:
            network_identity = _direct_client_address(
                request
            )
        except Exception:
            # Authentication policy itself remains responsible for
            # rejecting an unusable request boundary. Audit enrichment
            # never changes the route result.
            network_identity = None

    try:
        return bool(security_audit_log.record(
            action=action,
            outcome=outcome,
            actor_identity=actor_identity,
            resource_type=resource_type,
            resource_identity=resource_identity,
            reason_code=reason_code,
            network_identity=network_identity,
        ))
    except Exception:
        # Never expose database connection details or clinical data.
        return False


def _direct_client_address(request: Request) -> str:
    """Use only the address supplied by the ASGI server.

    Forwarded headers are intentionally ignored here. Production must
    configure its trusted proxy boundary in the ASGI server instead of
    allowing callers to choose their own rate-limit identity.
    """
    client = getattr(request, "client", None)
    address = str(getattr(client, "host", "") or "").strip()
    if not address:
        raise RateLimitUnavailable(
            "Authentication client address is unavailable"
        )
    return address


def _enforce_authentication_rate_limit(
    *,
    action: str,
    identity: str,
    request: Request,
):
    settings = AUTH_RATE_LIMIT_SETTINGS
    network_subject = None

    try:
        network_subject = _direct_client_address(request)

        identity_subject = (
            identity or "<invalid-identity>"
        )

        if action == "signup":
            rules = (
                RateLimitRule(
                    dimension="identity",
                    subject=identity_subject,
                    limit=settings.signup_identity_limit,
                    window_seconds=(
                        settings.signup_window_seconds
                    ),
                ),
                RateLimitRule(
                    dimension="network",
                    subject=network_subject,
                    limit=settings.signup_network_limit,
                    window_seconds=(
                        settings.signup_window_seconds
                    ),
                ),
            )
        elif action == "login":
            rules = (
                RateLimitRule(
                    dimension="identity_network",
                    subject=(
                        f"{identity_subject}"
                        f"\x00{network_subject}"
                    ),
                    limit=(
                        settings
                        .login_identity_network_limit
                    ),
                    window_seconds=(
                        settings.login_window_seconds
                    ),
                ),
                RateLimitRule(
                    dimension="network",
                    subject=network_subject,
                    limit=settings.login_network_limit,
                    window_seconds=(
                        settings.login_window_seconds
                    ),
                ),
            )
        elif action == "verification_resend":
            rules = (
                RateLimitRule(
                    dimension="identity_cooldown",
                    subject=identity_subject,
                    limit=1,
                    window_seconds=(
                        settings.resend_cooldown_seconds
                    ),
                ),
                RateLimitRule(
                    dimension="identity_daily",
                    subject=identity_subject,
                    limit=(
                        settings
                        .resend_identity_daily_limit
                    ),
                    window_seconds=(
                        settings
                        .resend_daily_window_seconds
                    ),
                ),
                RateLimitRule(
                    dimension="network_daily",
                    subject=network_subject,
                    limit=(
                        settings
                        .resend_network_daily_limit
                    ),
                    window_seconds=(
                        settings
                        .resend_daily_window_seconds
                    ),
                ),
            )
        elif action == "password_reset_request":
            rules = (
                RateLimitRule(
                    dimension="identity_cooldown",
                    subject=identity_subject,
                    limit=1,
                    window_seconds=(
                        settings
                        .password_reset_cooldown_seconds
                    ),
                ),
                RateLimitRule(
                    dimension="identity_daily",
                    subject=identity_subject,
                    limit=(
                        settings
                        .password_reset_identity_daily_limit
                    ),
                    window_seconds=(
                        settings
                        .password_reset_daily_window_seconds
                    ),
                ),
                RateLimitRule(
                    dimension="network_daily",
                    subject=network_subject,
                    limit=(
                        settings
                        .password_reset_network_daily_limit
                    ),
                    window_seconds=(
                        settings
                        .password_reset_daily_window_seconds
                    ),
                ),
            )
        else:
            raise RuntimeError(
                "Unsupported authentication rate-limit action"
            )

        decision = auth_rate_limiter.check(
            action=action,
            rules=rules,
        )
    except RateLimitUnavailable as error:
        # Never expose Redis hosts, credentials or connection details.
        LOGGER.error(
            "Authentication rate limiter unavailable (%s)",
            type(error).__name__,
        )
        _security_audit_event(
            action=f"rate_limit.{action}",
            outcome="error",
            actor_identity=identity,
            resource_type="authentication",
            reason_code="limiter_unavailable",
            request=request,
        )
        raise HTTPException(
            status_code=503,
            detail="Authentication service temporarily unavailable",
        ) from error

    if not decision.allowed:
        _security_audit_event(
            action=f"rate_limit.{action}",
            outcome="denied",
            actor_identity=identity,
            resource_type="authentication",
            reason_code="limit_exceeded",
            request=request,
        )

        if action == "verification_resend":
            detail = "Too many verification requests"
        elif action == "password_reset_request":
            detail = "Too many password reset requests"
        else:
            detail = "Too many authentication attempts"
        raise HTTPException(
            status_code=429,
            detail=detail,
            headers={
                "Retry-After": str(
                    max(1, decision.retry_after_seconds)
                ),
            },
        )



def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )
        email = canonicalize_email(payload.get("sub"))
        token_auth_version = read_auth_version_claim(payload)
        if not email:
            raise HTTPException(
                status_code=401,
                detail="Invalid token",
            )
    except (JWTError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Invalid token",
        )

    user = db.query(User).filter(User.email == email).first()
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid token",
        )
    if token_auth_version != int(user.auth_version or 0):
        raise HTTPException(
            status_code=401,
            detail="Invalid token",
        )
    if not user.email_verified:
        raise HTTPException(
            status_code=403,
            detail="Email verification required",
        )

    return user

@app.post("/signup")
def signup(
    user: SignupSchema,
    request: Request,
    db: Session = Depends(get_db),
):
    email = canonicalize_email(user.email)
    if not email:
        raise HTTPException(status_code=400, detail="Email is required")

    _enforce_authentication_rate_limit(
        action="signup",
        identity=email,
        request=request,
    )

    existing_user = (
        db.query(User)
        .filter(User.email == email)
        .first()
    )
    if existing_user:
        _security_audit_event(
            action="account.signup",
            outcome="success",
            actor_identity=email,
            resource_type="account",
            reason_code="request_accepted",
            request=request,
        )
        return {
            "message": EMAIL_VERIFICATION_NEUTRAL_MESSAGE
        }

    development_auto_verify = (
        EMAIL_VERIFICATION_SETTINGS
        .development_auto_verify
    )
    if (
        not EMAIL_VERIFICATION_SETTINGS.enabled
        and not development_auto_verify
    ):
        _security_audit_event(
            action="account.signup",
            outcome="error",
            actor_identity=email,
            resource_type="account",
            reason_code="verification_unavailable",
            request=request,
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "Email verification service is "
                "not configured"
            ),
        )

    hashed_password = hash_password(user.password)

    new_user = User(
        email=email,
        name=user.name,
        password=hashed_password,
        email_verified=development_auto_verify,
        email_verified_at_ms=(
            time.time() * 1000
            if development_auto_verify
            else None
        ),
    )

    db.add(new_user)
    try:
        db.commit()
        db.refresh(new_user)
    except IntegrityError:
        # The unique constraint remains authoritative during a race.
        # Keep the public response neutral to avoid account discovery.
        db.rollback()
        _security_audit_event(
            action="account.signup",
            outcome="success",
            actor_identity=email,
            resource_type="account",
            reason_code="request_accepted",
            request=request,
        )
        return {
            "message": EMAIL_VERIFICATION_NEUTRAL_MESSAGE
        }

    if EMAIL_VERIFICATION_SETTINGS.enabled:
        try:
            _send_email_verification(
                email=email,
                name=new_user.name,
            )
        except EmailVerificationDeliveryError as error:
            LOGGER.error(
                "Verification email delivery failed (%s)",
                type(error).__name__,
            )
            _security_audit_event(
                action="account.signup",
                outcome="error",
                actor_identity=email,
                resource_type="account",
                reason_code="verification_delivery_failed",
                request=request,
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    "Verification email service is "
                    "temporarily unavailable"
                ),
            ) from error

    _security_audit_event(
        action="account.signup",
        outcome="success",
        actor_identity=email,
        resource_type="account",
        reason_code="account_created",
        request=request,
    )

    return {
        "message": EMAIL_VERIFICATION_NEUTRAL_MESSAGE
    }


@app.post("/email-verification/resend")
def resend_email_verification(
    request_data: EmailVerificationResendSchema,
    request: Request,
    db: Session = Depends(get_db),
):
    email = canonicalize_email(request_data.email)
    _enforce_authentication_rate_limit(
        action="verification_resend",
        identity=email,
        request=request,
    )

    if EMAIL_VERIFICATION_SETTINGS.enabled:
        user = (
            db.query(User)
            .filter(User.email == email)
            .first()
        )
        if user is not None and not user.email_verified:
            try:
                _send_email_verification(
                    email=user.email,
                    name=user.name,
                )
            except EmailVerificationDeliveryError as error:
                # Keep the response neutral: delivery failure must not
                # reveal whether the requested account exists.
                LOGGER.error(
                    "Verification resend failed (%s)",
                    type(error).__name__,
                )

    _security_audit_event(
        action="email_verification.resend",
        outcome="success",
        actor_identity=email,
        resource_type="account",
        reason_code="request_accepted",
        request=request,
    )

    return {
        "message": EMAIL_VERIFICATION_NEUTRAL_MESSAGE
    }


@app.post("/email-verification/confirm")
def confirm_email_verification(
    request_data: EmailVerificationConfirmSchema,
):
    service = email_verification_service
    if service is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Email verification service is "
                "temporarily unavailable"
            ),
        )

    try:
        identity = service.verify(
            request_data.token,
            password_hash_factory=lambda: hash_password(
                request_data.new_password
            ),
        )
    except VerificationTokenExpired as error:
        _security_audit_event(
            action="email_verification.confirm",
            outcome="denied",
            resource_type="account",
            reason_code="token_expired",
        )
        raise HTTPException(
            status_code=400,
            detail="Verification link has expired",
        ) from error
    except VerificationTokenInvalid as error:
        _security_audit_event(
            action="email_verification.confirm",
            outcome="denied",
            resource_type="account",
            reason_code="token_invalid",
        )
        raise HTTPException(
            status_code=400,
            detail="Verification link is invalid",
        ) from error

    _security_audit_event(
        action="email_verification.confirm",
        outcome="success",
        actor_identity=identity,
        resource_type="account",
        reason_code="ownership_verified",
    )

    return {
        "message": "Email verified successfully",
        "email": identity,
    }


@app.post("/password-reset/request")
def request_password_reset(
    request_data: PasswordResetRequestSchema,
    request: Request,
):
    email = canonicalize_email(request_data.email)
    _enforce_authentication_rate_limit(
        action="password_reset_request",
        identity=email,
        request=request,
    )

    if PASSWORD_RESET_SETTINGS.enabled:
        try:
            _send_password_reset(email=email)
        except (
            PasswordResetTokenInvalid,
            PasswordResetTokenCapacityReached,
        ):
            # Unknown, unverified and at-capacity accounts receive the
            # same public response and never disclose account state.
            pass
        except PasswordResetDeliveryError as error:
            # SMTP failures are also neutral to prevent enumeration.
            LOGGER.error(
                "Password reset request delivery failed (%s)",
                type(error).__name__,
            )

    _security_audit_event(
        action="password_reset.request",
        outcome="success",
        actor_identity=email,
        resource_type="account",
        reason_code="request_accepted",
        request=request,
    )

    return {
        "message": PASSWORD_RESET_NEUTRAL_MESSAGE
    }


@app.post("/password-reset/confirm")
async def confirm_password_reset(
    request_data: PasswordResetConfirmSchema,
):
    service = password_reset_service
    if service is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Password reset service is "
                "temporarily unavailable"
            ),
        )

    try:
        reset_result = service.reset_password_with_session(
            request_data.token,
            password_hash_factory=lambda: hash_password(
                request_data.new_password
            ),
        )
    except PasswordResetTokenExpired as error:
        _security_audit_event(
            action="password_reset.confirm",
            outcome="denied",
            resource_type="account",
            reason_code="token_expired",
        )
        raise HTTPException(
            status_code=400,
            detail="Password reset link has expired",
        ) from error
    except PasswordResetTokenInvalid as error:
        _security_audit_event(
            action="password_reset.confirm",
            outcome="denied",
            resource_type="account",
            reason_code="token_invalid",
        )
        raise HTTPException(
            status_code=400,
            detail="Password reset link is invalid",
        ) from error

    # The credential change and auth-version increment are already
    # committed. Record the new minimum version before returning so a
    # socket authenticated immediately before reset cannot remain live
    # or register after the reset race.
    await active_websocket_sessions.revoke_before(
        user_id=reset_result.user_id,
        minimum_auth_version=reset_result.auth_version,
    )

    # Notification delivery is best-effort and must never roll back or
    # hide the successful security operation.
    identity = reset_result.identity

    _security_audit_event(
        action="password_reset.confirm",
        outcome="success",
        actor_identity=identity,
        resource_type="account",
        reason_code="credentials_replaced",
    )

    try:
        password_changed_notification_sender.send(
            recipient=identity,
        )
    except PasswordResetDeliveryError as error:
        LOGGER.error(
            "Password changed notification failed (%s)",
            type(error).__name__,
        )

    return {
        "message": "Password reset successfully",
        "email": identity,
    }


@app.post("/login")
def login(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    email = canonicalize_email(form_data.username)
    _enforce_authentication_rate_limit(
        action="login",
        identity=email,
        request=request,
    )

    db_user = db.query(User).filter(User.email == email).first()
    password_hash = (
        db_user.password
        if db_user is not None
        else _DUMMY_PASSWORD_HASH
    )
    password_valid = verify_password(
        form_data.password,
        password_hash,
    )
    if db_user is None or not password_valid:
        _security_audit_event(
            action="authentication.login",
            outcome="denied",
            actor_identity=email,
            resource_type="account",
            reason_code="invalid_credentials",
            request=request,
        )
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials",
        )

    if not db_user.email_verified:
        _security_audit_event(
            action="authentication.login",
            outcome="denied",
            actor_identity=email,
            resource_type="account",
            reason_code="email_unverified",
            request=request,
        )
        raise HTTPException(
            status_code=403,
            detail="Email verification required",
        )

    access_token = create_access_token(
        {
            "sub": db_user.email,
            "av": int(db_user.auth_version or 0),
        }
    )
    _security_audit_event(
        action="authentication.login",
        outcome="success",
        actor_identity=db_user.email,
        resource_type="account",
        reason_code="credentials_valid",
        request=request,
    )
    return {"access_token": access_token, "token_type": "bearer"}


@app.post("/logout")
async def logout(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Revoke every access token and live socket for this account."""
    user_id = int(current_user.id)
    next_auth_version = int(
        current_user.auth_version or 0
    ) + 1

    try:
        updated = (
            db.query(User)
            .filter(User.id == current_user.id)
            .update(
                {
                    User.auth_version: (
                        User.auth_version + 1
                    ),
                },
                synchronize_session=False,
            )
        )

        if updated != 1:
            db.rollback()
            raise HTTPException(
                status_code=401,
                detail="Invalid token",
            )

        db.commit()
    except HTTPException:
        _security_audit_event(
            action="authentication.logout",
            outcome="denied",
            actor_identity=current_user.email,
            resource_type="account",
            reason_code="session_not_revoked",
        )
        raise
    except Exception:
        db.rollback()
        LOGGER.error(
            "Authentication session revocation failed"
        )
        _security_audit_event(
            action="authentication.logout",
            outcome="error",
            actor_identity=current_user.email,
            resource_type="account",
            reason_code="revocation_unavailable",
        )
        raise HTTPException(
            status_code=503,
            detail="Logout temporarily unavailable",
        )

    # The database revocation is authoritative. Registering its new
    # boundary and closing stale sockets happens before logout returns.
    await active_websocket_sessions.revoke_before(
        user_id=user_id,
        minimum_auth_version=next_auth_version,
    )

    _security_audit_event(
        action="authentication.logout",
        outcome="success",
        actor_identity=current_user.email,
        resource_type="account",
        reason_code="sessions_revoked",
    )

    return {"message": "Logged out"}


@app.get("/me")
def read_users_me(current_user: User = Depends(get_current_user)):
    return {"email": current_user.email, "name": current_user.name}


consultation_directory = ConsultationDirectory()



WS_TICKET_RATE_SETTINGS = (
    WebSocketTicketRateLimitSettings.from_env()
)


def _enforce_websocket_ticket_rate_limit(
    *,
    account_identity: str,
    request: Request,
) -> None:
    try:
        network_identity = _direct_client_address(request)
        rules = WS_TICKET_RATE_SETTINGS.rules(
            account=account_identity,
            network=network_identity,
        )
        decision = auth_rate_limiter.check(
            action="websocket_ticket",
            rules=rules,
        )
    except RateLimitUnavailable as error:
        LOGGER.error(
            "WebSocket ticket limiter unavailable (%s)",
            type(error).__name__,
        )
        _security_audit_event(
            action="rate_limit.websocket_ticket",
            outcome="error",
            actor_identity=account_identity,
            resource_type="authentication",
            reason_code="limiter_unavailable",
            request=request,
        )
        raise HTTPException(
            status_code=503,
            detail="Ticket service temporarily unavailable",
        ) from error

    if not decision.allowed:
        _security_audit_event(
            action="rate_limit.websocket_ticket",
            outcome="denied",
            actor_identity=account_identity,
            resource_type="authentication",
            reason_code="limit_exceeded",
            request=request,
        )
        raise HTTPException(
            status_code=429,
            detail="Too many ticket requests",
            headers={
                "Retry-After": str(
                    max(1, decision.retry_after_seconds)
                )
            },
        )


@app.post("/websocket-ticket")
async def issue_websocket_ticket(
    request_data: WebSocketTicketRequestSchema,
    request: Request,
    current_user: User = Depends(get_current_user),
):
    role = (
        request_data.role
        if request_data.purpose == "interpreter"
        else None
    )

    if request_data.purpose == "interpreter":
        if role is None or request_data.language is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Interpreter tickets require role "
                    "and language"
                ),
            )
    elif (
        request_data.role is not None
        or request_data.language is not None
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Signaling tickets do not accept "
                "interpreter fields"
            ),
        )

    await asyncio.to_thread(
        _enforce_websocket_ticket_rate_limit,
        account_identity=current_user.email,
        request=request,
    )

    try:
        allowed = await websocket_ticket_authorizer.authorize(
            participant_id=current_user.email,
            room_id=request_data.consultation_id,
            role=role,
        )
    except Exception:
        LOGGER.error(
            "WebSocket ticket authorization failed"
        )
        _security_audit_event(
            action="websocket_ticket.issue",
            outcome="error",
            actor_identity=current_user.email,
            resource_type="consultation",
            resource_identity=(
                request_data.consultation_id
            ),
            reason_code="authorization_unavailable",
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "WebSocket ticket service is "
                "temporarily unavailable"
            ),
        )

    if not allowed:
        _security_audit_event(
            action="websocket_ticket.issue",
            outcome="denied",
            actor_identity=current_user.email,
            resource_type="consultation",
            resource_identity=(
                request_data.consultation_id
            ),
            reason_code="not_participant",
        )
        raise HTTPException(
            status_code=403,
            detail="Not a participant in this consultation",
        )

    try:
        ticket = websocket_ticket_service.issue(
            user_id=int(current_user.id),
            auth_version=int(
                current_user.auth_version or 0
            ),
            purpose=request_data.purpose,
            consultation_id=request_data.consultation_id,
            role=request_data.role or "",
            language=request_data.language or "",
        )
    except WebSocketTicketUnavailable:
        _security_audit_event(
            action="websocket_ticket.issue",
            outcome="error",
            actor_identity=current_user.email,
            resource_type="consultation",
            resource_identity=(
                request_data.consultation_id
            ),
            reason_code="ticket_store_unavailable",
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "WebSocket ticket service is "
                "temporarily unavailable"
            ),
        )
    except ValueError:
        _security_audit_event(
            action="websocket_ticket.issue",
            outcome="denied",
            actor_identity=current_user.email,
            resource_type="consultation",
            resource_identity=(
                request_data.consultation_id
            ),
            reason_code="invalid_request",
        )
        raise HTTPException(
            status_code=400,
            detail="Invalid WebSocket ticket request",
        )

    _security_audit_event(
        action="websocket_ticket.issue",
        outcome="success",
        actor_identity=current_user.email,
        resource_type="consultation",
        resource_identity=request_data.consultation_id,
        reason_code="ticket_issued",
    )

    return {
        "ticket": ticket,
        "expires_in": (
            WEBSOCKET_TICKET_SETTINGS.ttl_seconds
        ),
    }


@app.get("/consultations")
async def list_consultations(
    current_user: User = Depends(get_current_user),
):
    """The consultations this account is a participant in.

    Read only and scoped to the caller. Granting access stays out of
    band, so that an authenticated user cannot write themselves into
    someone else's consultation.
    """
    return {
        "consultations": await consultation_directory.for_participant(
            current_user.email
        )
    }


transcript_archive = TranscriptArchive()



async def _audit_phi_transcript(
    *,
    action: str,
    outcome: str,
    actor_identity: str,
    consultation_id: str,
    reason_code: str,
    require_durable: bool = False,
) -> None:
    # Do not store clinical text, raw identifiers, or
    # exception messages in the security audit record.
    written = await asyncio.to_thread(
        _security_audit_event,
        action=action,
        outcome=outcome,
        resource_type="consultation",
        actor_identity=actor_identity,
        resource_identity=consultation_id,
        reason_code=reason_code,
    )

    if require_durable and not written:
        raise HTTPException(
            status_code=503,
            detail="Transcript audit service temporarily unavailable",
        )


@app.get("/consultations/{consultation_id}/transcript")
async def read_transcript(
    consultation_id: str,
    current_user: User = Depends(get_current_user),
):
    try:
        turns = await transcript_archive.for_consultation(
            consultation_id=consultation_id,
            participant_id=current_user.email,
        )
    except TranscriptAccessDenied:
        await _audit_phi_transcript(
            action="phi.transcript.read",
            outcome="denied",
            actor_identity=current_user.email,
            consultation_id=consultation_id,
            reason_code="access_denied",
        )
        raise HTTPException(
            status_code=403,
            detail="Not a participant in this consultation",
        )
    except Exception:
        await _audit_phi_transcript(
            action="phi.transcript.read",
            outcome="error",
            actor_identity=current_user.email,
            consultation_id=consultation_id,
            reason_code="operation_failed",
        )
        raise

    await _audit_phi_transcript(
        action="phi.transcript.read",
        outcome="success",
        actor_identity=current_user.email,
        consultation_id=consultation_id,
        reason_code="access_allowed",
        require_durable=True,
    )

    return {
        "consultation_id": consultation_id,
        "retained": transcript_archive.retain,
        "turns": turns,
    }


@app.delete("/consultations/{consultation_id}/transcript")
async def erase_transcript(
    consultation_id: str,
    current_user: User = Depends(get_current_user),
):
    try:
        removed = await transcript_archive.erase_audited(
            consultation_id=consultation_id,
            participant_id=current_user.email,
            audit_writer=security_audit_log,
        )
    except TranscriptAccessDenied:
        await _audit_phi_transcript(
            action="phi.transcript.erase",
            outcome="denied",
            actor_identity=current_user.email,
            consultation_id=consultation_id,
            reason_code="access_denied",
        )
        raise HTTPException(
            status_code=403,
            detail="Not a participant in this consultation",
        )
    except Exception:
        # The atomic archive method rolls back DELETE and audit
        # on failure. This additional error event is best-effort.
        await _audit_phi_transcript(
            action="phi.transcript.erase",
            outcome="error",
            actor_identity=current_user.email,
            consultation_id=consultation_id,
            reason_code="operation_failed",
        )
        raise HTTPException(
            status_code=503,
            detail="Transcript deletion temporarily unavailable",
        ) from None

    return {
        "consultation_id": consultation_id,
        "removed": removed,
    }


@app.get("/health/interpreter")
def interpreter_health():
    return interpreter_integration.health_payload()
