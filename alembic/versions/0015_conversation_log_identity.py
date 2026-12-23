"""conversation logs — a transcript row names its turn and its user (ADR-6; ADR-21, Slice 3f)

A turn is written in two places: the transcript (`conversation_logs`), which is
the record, and memory's projection of it (`memory_turns`, or a `Turn` node while
the graph is the store), which is derived from the record and can be rebuilt from
it (ADR-6, Memory-Roadmap §1.1). For that, a transcript row has to say which turn
it is and whose. This revision gives it the two columns that say so.

- **`user_id` and `turn_id`.** Together they are the key of `memory_turns`
  (`(user_id, id)`), so a transcript row maps to exactly one projection row, and
  a projection built from the transcript keeps the ids that facts point at
  (`source_turn_id`).
- **A unique index on the pair**, over the rows that carry a `turn_id`: a turn
  is in the transcript once.
- **`user_id` is never the empty string**, as on the memory tables (0009).
- **The role memory queries run as (`agentx_memory`, 0010) may read the table and
  append to it.** On the PostgreSQL store a turn's transcript row and its
  projection are written in one transaction, inside the user's scope
  (`kit/agent_memory/memory/turn_log.py`).

Both columns are nullable and nothing is backfilled: a row written before this
revision keeps them empty, and every reader works on it as before. The table
gets no row-level security here. Isolating transcripts per tenant belongs to the
multi-user track (todo/backlog/memory-store-consolidation.md, "Slice 2 — the
schema").
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0015_conversation_log_identity"
down_revision: str | Sequence[str] | None = "0014_pgvector_extension_update"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# An append draws the row's id from the sequence behind `conversation_logs.id`,
# so the role needs that too. The sequence is asked for, not named: the database
# knows what it is called.
_SEQUENCE_PRIVILEGE = """
DO $sequence$
DECLARE
    log_ids text;
BEGIN
    log_ids := pg_get_serial_sequence('conversation_logs', 'id');
    IF log_ids IS NOT NULL THEN
        EXECUTE format('{action} USAGE ON SEQUENCE %s {preposition} agentx_memory', log_ids);
    END IF;
END
$sequence$
"""


def upgrade() -> None:
    op.execute(
        "ALTER TABLE conversation_logs "
        "ADD COLUMN user_id TEXT, "
        "ADD COLUMN turn_id TEXT, "
        "ADD CONSTRAINT conversation_logs_user_id_not_empty CHECK (user_id <> '')"
    )
    op.execute(
        "CREATE UNIQUE INDEX idx_logs_user_turn ON conversation_logs (user_id, turn_id) "
        "WHERE turn_id IS NOT NULL"
    )
    op.execute("GRANT SELECT, INSERT ON conversation_logs TO agentx_memory")
    op.execute(_SEQUENCE_PRIVILEGE.format(action="GRANT", preposition="TO"))


def downgrade() -> None:
    op.execute(_SEQUENCE_PRIVILEGE.format(action="REVOKE", preposition="FROM"))
    op.execute("REVOKE SELECT, INSERT ON conversation_logs FROM agentx_memory")
    op.execute("DROP INDEX IF EXISTS idx_logs_user_turn")
    op.execute(
        "ALTER TABLE conversation_logs "
        "DROP CONSTRAINT IF EXISTS conversation_logs_user_id_not_empty, "
        "DROP COLUMN IF EXISTS turn_id, "
        "DROP COLUMN IF EXISTS user_id"
    )
