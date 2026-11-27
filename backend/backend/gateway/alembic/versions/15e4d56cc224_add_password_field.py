"""add password field

Revision ID: 15e4d56cc224
Revises: 
Create Date: 2026-02-18 03:15:43.621868

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '15e4d56cc224'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade():
    op.add_column(
        'users',
        sa.Column('password', sa.String(), nullable=True)
    )


def downgrade():
    op.drop_column('users', 'password')
    # ### end Alembic commands ###
