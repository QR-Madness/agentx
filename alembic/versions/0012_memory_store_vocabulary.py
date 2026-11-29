"""memory store vocabulary — a forgotten fact says so, and an edge has a predicate (ADR-21, Slice 3c)

Two names agreed for the memory store (todo/backlog/memory-store-consolidation.md,
"Vocabulary"). The tables are empty until the cut (ADR-22), so both are free today.

**`memory_facts.forgotten_at`.** Forgetting a fact retires it from recall and keeps
it on record. The graph had no state for that: it marked the fact as about the
past and dropped its salience to 0.05, and every search tested for the pair. A
fact that really was about the past, and had decayed that far, read as forgotten.
Here the time of forgetting is the state, beside `superseded_at`, and nothing else
about the fact changes.

**`memory_edges.label` becomes `predicate`.** It holds what a relationship means
("works for", "part of") where one kind of relationship carries several meanings.
Predicate is the word for that; a label is something else in a graph database.
The column stays part of the primary key.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0012_memory_store_vocabulary"
down_revision: str | Sequence[str] | None = "0011_memory_store_fillfactor"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE memory_facts ADD COLUMN forgotten_at TIMESTAMPTZ")
    op.execute("ALTER TABLE memory_edges RENAME COLUMN label TO predicate")


def downgrade() -> None:
    op.execute("ALTER TABLE memory_edges RENAME COLUMN predicate TO label")
    op.execute("ALTER TABLE memory_facts DROP COLUMN forgotten_at")
