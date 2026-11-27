from sqlalchemy import (
    Boolean,
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from .database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True)
    name = Column(String)
    password = Column(String)

    # Every access token carries this value. Incrementing it revokes
    # every token issued for an older authentication state without
    # storing raw JWTs or maintaining an unbounded token blacklist.
    auth_version = Column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )

    # Consultation access is eventually restricted to accounts whose
    # email ownership has been proved through a single-use token.
    email_verified = Column(
        Boolean,
        nullable=False,
        default=False,
        server_default="0",
    )
    email_verified_at_ms = Column(
        Float,
        nullable=True,
    )

    # Explicit language-specific spoken names supplied with consent.
    # Generic profile names are deliberately not used as ASR hints.
    spoken_names_json = Column(
        Text,
        nullable=False,
        default="{}",
    )


class EmailVerificationToken(Base):
    """Hashed, expiring proof of email ownership.

    Raw verification tokens are sent to users and never stored. Issuing
    a replacement invalidates every older token for the same account.
    """

    __tablename__ = "email_verification_tokens"
    __table_args__ = (
        UniqueConstraint(
            "token_digest",
            name="uq_email_verification_token_digest",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    token_digest = Column(
        String(64),
        nullable=False,
        index=True,
    )
    created_at_ms = Column(Float, nullable=False)
    expires_at_ms = Column(Float, nullable=False)
    consumed_at_ms = Column(Float, nullable=True)


class PasswordResetToken(Base):
    """Hashed, expiring, single-use password recovery proof."""

    __tablename__ = "password_reset_tokens"
    __table_args__ = (
        UniqueConstraint(
            "token_digest",
            name="uq_password_reset_token_digest",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    token_digest = Column(
        String(64),
        nullable=False,
        index=True,
    )
    created_at_ms = Column(Float, nullable=False)
    expires_at_ms = Column(Float, nullable=False)
    consumed_at_ms = Column(Float, nullable=True)


class ConsultationAccess(Base):
    __tablename__ = "consultation_access"

    id = Column(Integer, primary_key=True, index=True)
    consultation_id = Column(
        String,
        unique=True,
        index=True,
        nullable=False,
    )
    patient_email = Column(
        String,
        index=True,
        nullable=False,
    )
    doctor_email = Column(
        String,
        index=True,
        nullable=False,
    )

    # Language-specific terms approved for this consultation.
    # JSON is used for SQLite/Postgres portability in this gateway.
    asr_vocabulary_json = Column(
        Text,
        nullable=False,
        default="{}",
    )


class ConsultationTranscript(Base):
    """What was said in a consultation, in both languages.

    Written only where the deployment has set MEDUNO_RETAIN_TRANSCRIPTS.
    This is clinical conversation, so keeping it is a decision the
    deployment makes, never a default.
    """

    __tablename__ = "consultation_transcripts"
    __table_args__ = (
        # A retried turn carries the same direction and sequence.
        UniqueConstraint(
            "consultation_id",
            "direction",
            "sequence",
            name="uq_consultation_turn",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    consultation_id = Column(String, index=True, nullable=False)
    sequence = Column(Integer, nullable=False)
    direction = Column(String, nullable=False)
    speaker_id = Column(String, nullable=False)
    source_text = Column(String, nullable=False, default="")
    translated_text = Column(String, nullable=False, default="")
    source_language = Column(String, nullable=False, default="")
    target_language = Column(String, nullable=False, default="")
    created_at_ms = Column(Float, nullable=False)

class ClinicalFailureOutbox(Base):
    """Minimal durable delivery intent; NEVER store audio/transcripts here.

    Consultation and recipient references are sensitive routing metadata.
    They require authorized reads, bounded retention, and protected backups.
    """

    __tablename__ = "clinical_failure_outbox"
    __table_args__ = (
        UniqueConstraint("event_id", "recipient_id", name="uq_clinical_failure_delivery"),
    )

    id = Column(Integer, primary_key=True)
    event_id = Column(String(64), nullable=False)
    consultation_id = Column(String(255), nullable=False)
    recipient_id = Column(String(255), nullable=False)
    reason_code = Column(String(64), nullable=False)
    created_at_ms = Column(Float, nullable=False)
    expires_at_ms = Column(Float, nullable=False)
    delivered_at_ms = Column(Float, nullable=True)


class ClinicalEventRoute(Base):
    """Durable, bounded routing metadata for a referenced clinical event.

    No transcript, audio, translation, or error detail may be stored here.
    This table is NOT an outbox; these rows are NOT deliverable notifications.
    """

    __tablename__ = "clinical_event_routes"
    __table_args__ = (
        UniqueConstraint("payload_ref", name="uq_clinical_event_route_payload_ref"),
    )

    id = Column(Integer, primary_key=True)
    payload_ref = Column(String(512), nullable=False)
    stream_key = Column(String(255), nullable=False)
    event_id = Column(String(64), nullable=False)
    consultation_id = Column(String(255), nullable=False)
    recipient_id = Column(String(255), nullable=False)
    payload_deadline_ms = Column(Float, nullable=False)
    route_expires_at_ms = Column(Float, nullable=False)
    completed_at_ms = Column(Float, nullable=True)


class SecurityAuditEvent(Base):
    """Append-only, privacy-preserving security event.

    Raw email addresses, network addresses, consultation identifiers,
    credentials, tokens, and free-form exception text never belong in
    this table. Stable identifiers are stored only as keyed digests.
    """

    __tablename__ = "security_audit_events"

    id = Column(Integer, primary_key=True, index=True)
    occurred_at_ms = Column(
        Float,
        nullable=False,
        index=True,
    )
    action = Column(
        String(64),
        nullable=False,
        index=True,
    )
    outcome = Column(
        String(16),
        nullable=False,
        index=True,
    )
    actor_digest = Column(
        String(64),
        nullable=True,
        index=True,
    )
    resource_type = Column(
        String(32),
        nullable=False,
    )
    resource_digest = Column(
        String(64),
        nullable=True,
        index=True,
    )
    reason_code = Column(
        String(64),
        nullable=False,
        default="",
        server_default="",
    )
    request_id = Column(
        String(64),
        nullable=True,
        index=True,
    )
    network_digest = Column(
        String(64),
        nullable=True,
        index=True,
    )
