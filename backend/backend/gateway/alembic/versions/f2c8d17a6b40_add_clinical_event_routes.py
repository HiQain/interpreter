"""Add durable, metadata-only clinical event route journal.

Revision ID: f2c8d17a6b40
Revises: e5c7b2a9d310

No audio/transcript columns, no automatic migration execution.
"""
from alembic import op
import sqlalchemy as sa

revision = "f2c8d17a6b40"
down_revision = "e5c7b2a9d310"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "clinical_event_routes",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("payload_ref", sa.String(length=512), nullable=False),
        sa.Column("stream_key", sa.String(length=255), nullable=False),
        sa.Column("event_id", sa.String(length=64), nullable=False),
        sa.Column("consultation_id", sa.String(length=255), nullable=False),
        sa.Column("recipient_id", sa.String(length=255), nullable=False),
        sa.Column("payload_deadline_ms", sa.Float(), nullable=False),
        sa.Column("route_expires_at_ms", sa.Float(), nullable=False),
        sa.Column("completed_at_ms", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("payload_ref", name="uq_clinical_event_route_payload_ref"),
    )
    op.create_index(
        "ix_clinical_event_routes_reconcile", "clinical_event_routes",
        ["completed_at_ms", "payload_deadline_ms"]
    )
    op.create_index(
        "ix_clinical_event_routes_expiry", "clinical_event_routes",
        ["route_expires_at_ms"]
    )


def downgrade():
    op.drop_index("ix_clinical_event_routes_expiry", table_name="clinical_event_routes")
    op.drop_index("ix_clinical_event_routes_reconcile", table_name="clinical_event_routes")
    op.drop_table("clinical_event_routes")
