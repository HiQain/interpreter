"""add clinical failure notification outbox

Revision ID: e5c7b2a9d310
Revises: d9f4a2b7c610
"""
from alembic import op
import sqlalchemy as sa

revision = "e5c7b2a9d310"
down_revision = "d9f4a2b7c610"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "clinical_failure_outbox",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("event_id", sa.String(length=64), nullable=False),
        sa.Column("consultation_id", sa.String(length=255), nullable=False),
        sa.Column("recipient_id", sa.String(length=255), nullable=False),
        sa.Column("reason_code", sa.String(length=64), nullable=False),
        sa.Column("created_at_ms", sa.Float(), nullable=False),
        sa.Column("expires_at_ms", sa.Float(), nullable=False),
        sa.Column("delivered_at_ms", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("event_id", "recipient_id", name="uq_clinical_failure_delivery"),
    )
    op.create_index("ix_clinical_failure_outbox_expires", "clinical_failure_outbox", ["expires_at_ms"])
    op.create_index("ix_clinical_failure_outbox_pending", "clinical_failure_outbox", ["delivered_at_ms"])


def downgrade():
    op.drop_index("ix_clinical_failure_outbox_pending", table_name="clinical_failure_outbox")
    op.drop_index("ix_clinical_failure_outbox_expires", table_name="clinical_failure_outbox")
    op.drop_table("clinical_failure_outbox")
