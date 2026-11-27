"""Add trusted language-specific ASR vocabulary.

Revision ID: e8b4a1c7d390
Revises: c3f1a7d92b40
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e8b4a1c7d390"
down_revision: Union[str, Sequence[str], None] = (
    "c3f1a7d92b40"
)
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade():
    op.add_column(
        "users",
        sa.Column(
            "spoken_names_json",
            sa.Text(),
            nullable=False,
            server_default="{}",
        ),
    )
    op.add_column(
        "consultation_access",
        sa.Column(
            "asr_vocabulary_json",
            sa.Text(),
            nullable=False,
            server_default="{}",
        ),
    )


def downgrade():
    op.drop_column(
        "consultation_access",
        "asr_vocabulary_json",
    )
    op.drop_column(
        "users",
        "spoken_names_json",
    )
