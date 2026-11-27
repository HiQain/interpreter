"""add durable security audit events

Revision ID: d9f4a2b7c610
Revises: c8e3f1a2b940
"""

from alembic import op
import sqlalchemy as sa


revision = "d9f4a2b7c610"
down_revision = "c8e3f1a2b940"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "security_audit_events",
        sa.Column(
            "id",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "occurred_at_ms",
            sa.Float(),
            nullable=False,
        ),
        sa.Column(
            "action",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "outcome",
            sa.String(length=16),
            nullable=False,
        ),
        sa.Column(
            "actor_digest",
            sa.String(length=64),
            nullable=True,
        ),
        sa.Column(
            "resource_type",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "resource_digest",
            sa.String(length=64),
            nullable=True,
        ),
        sa.Column(
            "reason_code",
            sa.String(length=64),
            nullable=False,
            server_default="",
        ),
        sa.Column(
            "request_id",
            sa.String(length=64),
            nullable=True,
        ),
        sa.Column(
            "network_digest",
            sa.String(length=64),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    for column in (
        "id",
        "occurred_at_ms",
        "action",
        "outcome",
        "actor_digest",
        "resource_digest",
        "request_id",
        "network_digest",
    ):
        op.create_index(
            f"ix_security_audit_events_{column}",
            "security_audit_events",
            [column],
            unique=False,
        )


def downgrade():
    for column in (
        "network_digest",
        "request_id",
        "resource_digest",
        "actor_digest",
        "outcome",
        "action",
        "occurred_at_ms",
        "id",
    ):
        op.drop_index(
            f"ix_security_audit_events_{column}",
            table_name="security_audit_events",
        )

    op.drop_table("security_audit_events")
