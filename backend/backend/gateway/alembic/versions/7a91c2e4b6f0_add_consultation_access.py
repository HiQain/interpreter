"""add consultation access

Revision ID: 7a91c2e4b6f0
Revises: 15e4d56cc224
Create Date: 2026-09-12
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "7a91c2e4b6f0"
down_revision: Union[str, Sequence[str], None] = "15e4d56cc224"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade():
    op.create_table(
        "consultation_access",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("consultation_id", sa.String(), nullable=False),
        sa.Column("patient_email", sa.String(), nullable=False),
        sa.Column("doctor_email", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("consultation_id"),
    )

    op.create_index(
        op.f("ix_consultation_access_id"),
        "consultation_access",
        ["id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_consultation_access_consultation_id"),
        "consultation_access",
        ["consultation_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_consultation_access_patient_email"),
        "consultation_access",
        ["patient_email"],
        unique=False,
    )
    op.create_index(
        op.f("ix_consultation_access_doctor_email"),
        "consultation_access",
        ["doctor_email"],
        unique=False,
    )


def downgrade():
    op.drop_index(
        op.f("ix_consultation_access_doctor_email"),
        table_name="consultation_access",
    )
    op.drop_index(
        op.f("ix_consultation_access_patient_email"),
        table_name="consultation_access",
    )
    op.drop_index(
        op.f("ix_consultation_access_consultation_id"),
        table_name="consultation_access",
    )
    op.drop_index(
        op.f("ix_consultation_access_id"),
        table_name="consultation_access",
    )
    op.drop_table("consultation_access")
