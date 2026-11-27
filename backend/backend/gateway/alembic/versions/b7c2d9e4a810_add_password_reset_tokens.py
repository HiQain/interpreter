"""add password reset tokens

Revision ID: b7c2d9e4a810
Revises: a6d4e91f2c70
"""

from alembic import op
import sqlalchemy as sa


revision = "b7c2d9e4a810"
down_revision = "a6d4e91f2c70"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "password_reset_tokens",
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
            name="uq_password_reset_token_digest",
        ),
    )

    op.create_index(
        "ix_password_reset_tokens_id",
        "password_reset_tokens",
        ["id"],
        unique=False,
    )
    op.create_index(
        "ix_password_reset_tokens_user_id",
        "password_reset_tokens",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        "ix_password_reset_tokens_token_digest",
        "password_reset_tokens",
        ["token_digest"],
        unique=False,
    )


def downgrade():
    op.drop_index(
        "ix_password_reset_tokens_token_digest",
        table_name="password_reset_tokens",
    )
    op.drop_index(
        "ix_password_reset_tokens_user_id",
        table_name="password_reset_tokens",
    )
    op.drop_index(
        "ix_password_reset_tokens_id",
        table_name="password_reset_tokens",
    )
    op.drop_table("password_reset_tokens")
