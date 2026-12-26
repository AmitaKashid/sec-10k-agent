"""Record verified SEC fact provenance without rewriting existing rows.

Revision ID: 0006
Revises: 0005
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("xbrl_facts", sa.Column("source_tag", sa.Text(), nullable=True))
    op.add_column("xbrl_facts", sa.Column("period_anchor_accession", sa.Text(), nullable=True))
    op.add_column(
        "xbrl_facts",
        sa.Column("provenance_verified", sa.Boolean(), server_default=sa.false(), nullable=False),
    )


def downgrade() -> None:
    op.drop_column("xbrl_facts", "provenance_verified")
    op.drop_column("xbrl_facts", "period_anchor_accession")
    op.drop_column("xbrl_facts", "source_tag")
