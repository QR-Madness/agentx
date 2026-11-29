"""memory store fill factor — room on the page for the rows recall stamps (ADR-21, Slice 3b)

Recall stamps the facts and entities it returns (`last_accessed`, `access_count`):
the signal that decay and promotion read. In PostgreSQL an update writes a new
copy of the row. When the copy fits on the row's own page and no indexed column
changed, no index is touched. When it does not fit, every index of the table gets
a new entry, the vector index among them, and that costs a search of it. Pages are
filled completely by default, so on these tables the costly case was the usual one.

Measured on 20,000 facts with 1024-dimension vectors (PostgreSQL 16.14, pgvector
0.8.2), stamping the 50 rows of one search in one transaction, median:

    fill factor      a fact's first stamp      facts recalled again and again
    100 (default)    65 ms                     9.4 ms
    90               32 ms                     6.5 ms
    80               13.5 ms                   3.4 ms

At 80 a stamp costs about what its round trip costs (2.8 ms with no write at all).
The price is a heap a quarter larger (37 MB to 47 MB for 120,000 facts), which is
small beside the vectors and indexes stored with it (280 MB).

The tables are empty until the cut (ADR-22), so the setting covers every page they
will ever have; nothing is rewritten here. It applies to the two tables recall
stamps. The procedural tables keep counters too and get the same treatment with
their twin, once measured.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011_memory_store_fillfactor"
down_revision: str | Sequence[str] | None = "0010_memory_store_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# The tables whose rows recall stamps, and the share of each page they fill.
STAMPED_TABLES = ("memory_entities", "memory_facts")
FILLFACTOR = 80


def upgrade() -> None:
    for table in STAMPED_TABLES:
        # Identifiers and the number come from the constants above, never from input.
        op.execute(f"ALTER TABLE {table} SET (fillfactor = {FILLFACTOR})")


def downgrade() -> None:
    for table in STAMPED_TABLES:
        op.execute(f"ALTER TABLE {table} RESET (fillfactor)")
