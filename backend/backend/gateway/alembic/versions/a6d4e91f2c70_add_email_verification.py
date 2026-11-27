"""add email ownership verification

Revision ID: a6d4e91f2c70
Revises: f4c8d2a91b60
Create Date: 2026-10-28
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a6d4e91f2c70"
down_revision: Union[str, Sequence[str], None] = (
    "f4c8d2a91b60"
)
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column(
            "email_verified",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    op.add_column(
        "users",
        sa.Column(
            "email_verified_at_ms",
            sa.Float(),
            nullable=True,
        ),
    )

    op.create_table(
        "email_verification_tokens",
        sa.Column(
            "id",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "token_digest",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "created_at_ms",
            sa.Float(),
            nullable=False,
        ),
        sa.Column(
            "expires_at_ms",
            sa.Float(),
            nullable=False,
        ),
        sa.Column(
            "consumed_at_ms",
            sa.Float(),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "token_digest",
            name="uq_email_verification_token_digest",
        ),
    )
    op.create_index(
        op.f(
            "ix_email_verification_tokens_id"
        ),
        "email_verification_tokens",
        ["id"],
        unique=False,
    )
    op.create_index(
        op.f(
            "ix_email_verification_tokens_user_id"
        ),
        "email_verification_tokens",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        op.f(
            "ix_email_verification_tokens_token_digest"
        ),
        "email_verification_tokens",
        ["token_digest"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        op.f(
            "ix_email_verification_tokens_token_digest"
        ),
        table_name="email_verification_tokens",
    )
    op.drop_index(
        op.f(
            "ix_email_verification_tokens_user_id"
        ),
        table_name="email_verification_tokens",
    )
    op.drop_index(
        op.f(
            "ix_email_verification_tokens_id"
        ),
        table_name="email_verification_tokens",
    )
    op.drop_table("email_verification_tokens")
    op.drop_column(
        "users",
        "email_verified_at_ms",
    )
    op.drop_column(
        "users",
        "email_verified",
    )
