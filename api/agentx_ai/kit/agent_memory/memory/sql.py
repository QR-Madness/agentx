"""What the memory classes share on their tables (Alembic ``0009``): who owns a row, how a
vector is written, the nearest rows to one, a channel's condition and a recall's stamp.

The sessions these run in are ``memory/scope.py``'s.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

_ITERATIVE_SCAN = text("SET LOCAL hnsw.iterative_scan = relaxed_order")

# The memory that a chat in `channel` shares: its own channel, and every one outside projects.
# What another project has learned by itself is that project's own.
SHARED_WITH = "({f}channel = :channel OR NOT starts_with({f}channel, '_project_'))"
# Whose forgetting counts for what is learned in `channel`. What is learned outside projects comes to
# all of them, so there it counts what any of them has forgotten.
COUNTS_FOR = "({f}channel = :channel OR NOT starts_with({f}channel, '_project_') OR NOT starts_with(CAST(:channel AS text), '_project_'))"

# When the fact `f` was said: with its message, and where that is gone, when it was stored.
SAID_AT = "COALESCE((SELECT t.timestamp FROM memory_turns t WHERE t.user_id = f.user_id AND t.id = f.source_turn_id), f.created_at)"


def require_user(user_id: str | None) -> str:
    """The owner of a row or a query. The memory tables have no rows without
    an owner, so a call that names nobody is refused."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("the PostgreSQL memory store needs a user id for every operation")
    return user_id


def texts(values: Any) -> list[str]:
    """The members of `values` that are text. An id or a name can come straight
    from a model's JSON, where a number or a list may stand where a string was
    asked for. Such a value names no row, instead of failing the statement it is
    bound to."""
    return [value for value in (values or []) if isinstance(value, str)]


def vector_literal(embedding: Sequence[float] | None) -> str | None:
    """A vector as pgvector reads it (``[0.1,0.2,…]``), or None for no vector."""
    if embedding is None:
        return None
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"


def embedder_name() -> str:
    """The model that produces this install's vectors, as the export envelope
    names it (``local:BAAI/bge-m3``). Stored beside every vector, so a change of
    model can find the rows it has to redo (Memory-Roadmap §1.3)."""
    from ..portability.schema import current_embedder_info

    return current_embedder_info().provider_model


def prepare_vector_search(session: Session) -> None:
    """Make the nearest-neighbor queries of this transaction keep scanning the
    index until they have enough rows that pass the row filters.

    The index knows distances, not owners: row-level security and every other
    condition are applied to what it returns. Measured on these tables (20,000
    turns, a user holding 60 of them, pgvector 0.8.2): without this, a search for
    that user's ten nearest turns returned none; in strict order it returned ten,
    nine of them right; in relaxed order, ten of ten. Relaxed order may hand rows
    back slightly out of order, so `nearest_rows` sorts them again.

    Needs pgvector 0.8 or later; says so when the database has less.
    """
    try:
        session.execute(_ITERATIVE_SCAN)
    except DBAPIError as err:
        raise RuntimeError(
            "The PostgreSQL memory store needs pgvector 0.8 or later (iterative index "
            "scans). Update the extension: ALTER EXTENSION vector UPDATE;"
        ) from err


# A filtered set of at most this many rows is ranked exactly, without the index.
# Measured on these tables (pgvector 0.8.2, 1024 dimensions, warm): an exact pass
# costs about 6 ms per 1,000 admitted rows (6 ms, 18 ms and 67 ms for 1,000, 5,000
# and 20,000), with every result right. The index took 3 ms for a user who holds
# nearly all of a table, but 39 ms at 0.94 recall for one who holds 60 of 20,000
# rows, where the exact pass took 0.3 ms. Slice 4 tunes this against real recall.
EXACT_SCAN_ROWS = 2000


def nearest_rows(
    session: Session,
    *,
    table: str,
    columns: str,
    where: str,
    params: dict[str, Any],
    embedding: Sequence[float],
    limit: int,
) -> list[dict[str, Any]]:
    """The `limit` rows of `table` nearest `embedding`, nearest first, each with
    its cosine ``distance``, among the rows that `where` and the session's scope
    admit. `table`, `columns` and `where` are the caller's own SQL, never input;
    `where` is empty or starts with ``AND``.

    Few admitted rows (``EXACT_SCAN_ROWS`` or fewer) are ranked exactly: faster
    than the index there, and never wrong. Otherwise the index is asked, and if it
    comes back with fewer rows than asked for, the admitted rows are ranked exactly
    after all. A short answer therefore always means there were no more rows to
    find, never that the index stopped looking (``hnsw.max_scan_tuples``). A
    `limit` of zero or less asks for nothing and gets it.
    """
    limit = int(limit)
    if limit <= 0:
        return []
    bound = {**params, "embedding": vector_literal(embedding), "limit": limit}
    exactly = text(f"""
        WITH admitted AS MATERIALIZED (
            SELECT {columns}, embedding FROM {table} WHERE embedding IS NOT NULL {where}
        )
        SELECT {columns}, embedding <=> CAST(:embedding AS vector) AS distance
          FROM admitted
         ORDER BY distance
         LIMIT :limit
    """)  # noqa: S608 — table, columns and filter are the caller's constants; values are bound

    def exact() -> list[dict[str, Any]]:
        return [dict(row) for row in session.execute(exactly, bound).mappings()]

    counted = text(f"""
        SELECT count(*) FROM (
            SELECT 1 FROM {table} WHERE embedding IS NOT NULL {where} LIMIT :cap
        ) AS admitted
    """)  # noqa: S608 — as above
    admitted = session.execute(counted, {**params, "cap": EXACT_SCAN_ROWS + 1}).scalar_one()
    if admitted <= EXACT_SCAN_ROWS:
        return exact()

    prepare_vector_search(session)
    by_index = text(f"""
        WITH nearest AS MATERIALIZED (
            SELECT {columns}, embedding <=> CAST(:embedding AS vector) AS distance
              FROM {table}
             WHERE embedding IS NOT NULL {where}
             ORDER BY embedding <=> CAST(:embedding AS vector)
             LIMIT :limit
        )
        SELECT * FROM nearest ORDER BY distance
    """)  # noqa: S608 — as above
    rows = [dict(row) for row in session.execute(by_index, bound).mappings()]
    return rows if len(rows) >= limit else exact()


def similarity(distance: Any) -> float:
    """The score recall expects for a cosine distance: 1 is identical and
    0.5 is unrelated, the scale every similarity threshold in the settings is on."""
    return 1.0 - float(distance) / 2.0


def channel_clause(
    channel: str | None, column: str = "channel", param: str = "channel",
) -> tuple[str, dict[str, Any]]:
    """A channel condition on `column` and its parameters, to append to a WHERE
    clause: empty or starting with ``AND``. `None` or ``_all`` is every channel,
    ``_global`` only itself, and a named channel is itself and ``_global``.

    `column` and `param` are the caller's own names, never input.
    """
    if channel is None or channel == "_all":
        return "", {}
    if channel == "_global":
        return f" AND {column} = '_global'", {}
    return f" AND ({column} = :{param} OR {column} = '_global')", {param: channel}


_RELAXED_COMMIT = text("SET LOCAL synchronous_commit = off")


def stamp_access(session: Session, table: str, ids: Sequence[str]) -> None:
    """Record that rows `ids` of `table` were just recalled (``last_accessed``,
    ``access_count``): the signal that decay and promotion read.

    A stamp is advice, not a record, and is written that way. A row another
    transaction holds is skipped instead of waited for, so a search never queues
    behind a writer and a missed stamp costs one count. And the transaction that
    carries it does not wait for its commit to reach the disk: a crash can lose the
    last moments of stamps and nothing else. Call this only where the stamp is the
    transaction's one write. `table` is the caller's constant, never input.
    """
    if not ids:
        return
    session.execute(_RELAXED_COMMIT)
    session.execute(text(f"""
        UPDATE {table}
           SET last_accessed = NOW(), access_count = access_count + 1
         WHERE id IN (
             SELECT id FROM {table} WHERE id = ANY(CAST(:ids AS text[]))
              ORDER BY id FOR UPDATE SKIP LOCKED
         )
    """), {"ids": list(ids)})  # noqa: S608 — the table is the caller's constant; ids are bound
