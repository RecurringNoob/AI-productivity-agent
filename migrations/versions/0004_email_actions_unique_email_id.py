"""
Migration 0004 — make email_actions the idempotency ledger for email triage.

Adds UNIQUE(email_id). The agent claims an email by inserting its row; the constraint
guarantees a message is processed (and replied to) at most once, even across restarts
and concurrent runs.

Revision ID: 0004
Revises: 0003
"""
from collections.abc import Sequence

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INDEX = "ix_emailaction_email_id"


def upgrade() -> None:
    # The table was never written to before this version, so existing rows cannot violate
    # the constraint.
    with op.batch_alter_table("emailaction") as batch_op:
        batch_op.create_index(INDEX, ["email_id"], unique=True)


def downgrade() -> None:
    with op.batch_alter_table("emailaction") as batch_op:
        batch_op.drop_index(INDEX)
