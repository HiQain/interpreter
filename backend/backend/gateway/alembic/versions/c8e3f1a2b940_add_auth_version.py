"""add authentication session version

Revision ID: c8e3f1a2b940
Revises: b7c2d9e4a810
"""

from alembic import op
import sqlalchemy as sa


revision = "c8e3f1a2b940"
down_revision = "b7c2d9e4a810"
branch_labels = None
depends_on = None


def upgrade():
    # Existing accounts begin at version zero, matching tokens issued
    # before the first explicit credential/session revocation.
    with op.batch_alter_table("users") as batch_op:
        batch_op.add_column(
            sa.Column(
                "auth_version",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )


def downgrade():
    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_column("auth_version")
