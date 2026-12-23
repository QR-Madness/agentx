"""memory turns — one time of consolidation per turn (ADR-21, Slice 3d)

The fourth name agreed for the memory store (todo/backlog/memory-store-consolidation.md,
"Vocabulary"). The tables are empty until the cut (ADR-22), so the change is free today.

A turn carried two marks, `consolidated` and `self_consolidated`: times, named
like flags. The sweep reads a turn once, and which sweep reads it is decided by
who spoke: the user's turns are read for facts, an assistant's for what the
agent learned about itself. No turn ever needed both, so a turn now has one
`consolidated_at`, and its role says which sweep set it.

A conversation keeps its two coarse marks (`memory_conversations.consolidated`
and `self_consolidated`): it has turns of both kinds, and each mark says when
that kind was last swept.

The two partial indexes that discovery reads keep their names and their shape;
only the column they test changes.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0013_memory_turn_consolidated_at"
down_revision: str | Sequence[str] | None = "0012_memory_store_vocabulary"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_PENDING = (
    "CREATE INDEX idx_memory_turns_pending_{who} ON memory_turns (conversation_id, turn_index) "
    "WHERE role = '{role}' AND {column} IS NULL"
)


def _drop_pending_indexes() -> None:
    op.execute("DROP INDEX IF EXISTS idx_memory_turns_pending_user")
    op.execute("DROP INDEX IF EXISTS idx_memory_turns_pending_assistant")


def upgrade() -> None:
    _drop_pending_indexes()
    op.execute("ALTER TABLE memory_turns DROP COLUMN consolidated, DROP COLUMN self_consolidated")
    op.execute("ALTER TABLE memory_turns ADD COLUMN consolidated_at TIMESTAMPTZ")
    op.execute(_PENDING.format(who="user", role="user", column="consolidated_at"))
    op.execute(_PENDING.format(who="assistant", role="assistant", column="consolidated_at"))


def downgrade() -> None:
    _drop_pending_indexes()
    op.execute("ALTER TABLE memory_turns DROP COLUMN consolidated_at")
    op.execute(
        "ALTER TABLE memory_turns ADD COLUMN consolidated TIMESTAMPTZ, "
        "ADD COLUMN self_consolidated TIMESTAMPTZ"
    )
    op.execute(_PENDING.format(who="user", role="user", column="consolidated"))
    op.execute(_PENDING.format(who="assistant", role="assistant", column="self_consolidated"))
