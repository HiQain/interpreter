"""add consultation transcripts

Only written where MEDUNO_RETAIN_TRANSCRIPTS is set. The table exists
either way so that turning retention on does not need a migration
during a consultation.

Revision ID: c3f1a7d92b40
Revises: 7a91c2e4b6f0
Create Date: 2026-09-24
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c3f1a7d92b40"
down_revision: Union[str, Sequence[str], None] = "7a91c2e4b6f0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade():
    op.create_table(
        "consultation_transcripts",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("consultation_id", sa.String(), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("direction", sa.String(), nullable=False),
        sa.Column("speaker_id", sa.String(), nullable=False),
        sa.Column("source_text", sa.String(), nullable=False),
        sa.Column("translated_text", sa.String(), nullable=False),
        sa.Column("source_language", sa.String(), nullable=False),
        sa.Column("target_language", sa.String(), nullable=False),
        sa.Column("created_at_ms", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        # A retried turn carries the same direction and sequence.
        sa.UniqueConstraint(
            "consultation_id",
            "direction",
            "sequence",
            name="uq_consultation_turn",
        ),
    )

    op.create_index(
        op.f("ix_consultation_transcripts_id"),
        "consultation_transcripts",
        ["id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_consultation_transcripts_consultation_id"),
        "consultation_transcripts",
        ["consultation_id"],
        unique=False,
    )


def downgrade():
    op.drop_index(
        op.f("ix_consultation_transcripts_consultation_id"),
        table_name="consultation_transcripts",
    )
    op.drop_index(
        op.f("ix_consultation_transcripts_id"),
        table_name="consultation_transcripts",
    )
    op.drop_table("consultation_transcripts")
