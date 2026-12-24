"""Seeding, readouts and wipes for the eval and debug harnesses.

``eval_consolidation``, ``eval_recall`` and ``debug_attribution`` seed memory, read
back what the pipeline stored and clean up after themselves. They run against a
sterile cluster (or a unique test user and channel prefix). Nothing in the running
app calls this class.

- **A seeded conversation has an owner.** Every row here has one, so
  ``seed_conversation`` and ``seed_outcome`` take the user the harness runs as.
- **One user's work stays in that user's scope.** A user's wipe, its access reset
  and its fact readout run where row-level security holds the line. Only what
  spans users (a prefix wipe, a channel readout, the run wipe) reaches past it,
  and this module cannot do that by itself: ``PgCrossUserStore.eval_harness()``
  hands the harness its way across users, so the cross-user store stays the one
  module that names the system scope.
- **An access reset is a return to the beginning.** ``last_accessed`` is never
  empty, so a reset puts it back to when the row was first seen, with a count of
  zero.
- **A live fact is one that is neither superseded nor forgotten.**
- **A conversation has one outcome.** It is two columns of the conversation, so
  seeding an outcome again replaces the one before.
- **The eval user is its rows.** Every row has an owner, tool statistics included,
  so the run's wipe removes every row the eval user owns and nothing of a run is
  left behind.
- **A wipe takes the rows that carry the channel,** relationships asserted in it
  included.
- **A wipe by channel prefix reaches every user's rows,** so it takes only a prefix
  of the eval commands' own channels (``eval_prefix``), and the prefix is matched as
  it is written: none of its characters is a wildcard.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ..scope import MEMORY_TABLES, user_scope
from . import require_user

# What every channel the eval commands make begins with (`_eval_`, `_evalr_`).
EVAL_CHANNEL_STEM = "_eval"

# The tables whose rows carry a channel, children before what they belong to.
_CHANNEL_TABLES = (
    "memory_edges", "memory_tool_invocations", "memory_procedures", "memory_strategies",
    "memory_goals", "memory_facts", "memory_entities", "memory_turns", "memory_conversations",
)
# The tables that keep what recall reinforces, and each one's "first seen".
_ACCESS_STATS = (("memory_entities", "first_seen"), ("memory_facts", "created_at"))

_LIVE = "f.superseded_at IS NULL AND f.forgotten_at IS NULL"

_LIVE_FACTS_ABOUT = text(f"""
    SELECT f.claim,
           COALESCE(array_agg(e.name ORDER BY e.name) FILTER (WHERE e.id IS NOT NULL), '{{}}') AS about
      FROM memory_facts f
      LEFT JOIN memory_edges x
             ON x.user_id = f.user_id AND x.src_type = 'fact' AND x.src_id = f.id
            AND x.rel = 'ABOUT' AND x.dst_type = 'entity'
      LEFT JOIN memory_entities e ON e.user_id = x.user_id AND e.id = x.dst_id
     WHERE f.user_id = :user_id AND f.channel = :channel AND {_LIVE}
     GROUP BY f.claim
     ORDER BY f.claim
""")  # noqa: S608 — built from this module's constants; values are bound

_SEED_CONVERSATION = text("""
    INSERT INTO memory_conversations (user_id, id, channel)
    VALUES (:user_id, :id, :channel)
    ON CONFLICT (user_id, id) DO UPDATE SET channel = EXCLUDED.channel
""")

_SEED_OUTCOME = text("""
    UPDATE memory_conversations
       SET outcome_success = :success, outcome_task_type = :task_type
     WHERE user_id = :user_id AND id = :id
""")

_CHANNEL_FACTS = text("""
    SELECT claim AS c, source_turn_id AS st FROM memory_facts
     WHERE channel = :channel ORDER BY user_id, created_at, id
""")
_CHANNEL_ENTITIES = text("""
    SELECT id, name AS n, aliases AS a FROM memory_entities
     WHERE channel = :channel ORDER BY user_id, first_seen, id
""")
_CHANNEL_RELATIONSHIPS = text("""
    SELECT a.name AS src, x.predicate AS t, b.name AS tgt
      FROM memory_edges x
      JOIN memory_entities a ON a.user_id = x.user_id AND a.id = x.src_id
      JOIN memory_entities b ON b.user_id = x.user_id AND b.id = x.dst_id
     WHERE x.rel = 'RELATES_TO' AND x.src_type = 'entity' AND x.dst_type = 'entity'
       AND a.channel = :channel AND b.channel = :channel
     ORDER BY x.user_id, a.name, x.predicate, b.name
""")

# A strategy learned from a conversation in the channel, found through the
# conversation it succeeded in.
_LEARNED_STRATEGY = text("""
    SELECT s.tool_sequence AS tools, s.description AS d
      FROM memory_strategies s
      JOIN memory_edges x
        ON x.user_id = s.user_id AND x.src_type = 'strategy' AND x.src_id = s.id
       AND x.rel = 'SUCCEEDED_IN' AND x.dst_type = 'conversation'
      JOIN memory_conversations c ON c.user_id = x.user_id AND c.id = x.dst_id
     WHERE c.channel = :channel
     ORDER BY s.created_at, s.id
     LIMIT 1
""")


def eval_prefix(prefix: Any) -> str:
    """`prefix`, once it is known to name eval channels and no others. Every channel
    begins with the empty prefix, and the built-in ones (``_global``, ``_self_…``,
    ``_project_…``) with ``_``, so a wipe by either would take every user's memory:
    whatever does not begin with ``_eval`` is refused."""
    if not isinstance(prefix, str) or not prefix.startswith(EVAL_CHANNEL_STEM):
        raise ValueError(
            "a wipe by channel prefix reaches every user, so the prefix must begin with "
            f"{EVAL_CHANNEL_STEM!r}: got {prefix!r}"
        )
    return prefix


def _rows(session: Session, statement: Any, params: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(row) for row in session.execute(statement, params).mappings()]


def _wipe_prefix(session: Session, prefix: str) -> None:
    for table in _CHANNEL_TABLES:
        session.execute(
            text(f"DELETE FROM {table} WHERE starts_with(channel, :prefix)"),  # noqa: S608 — a constant
            {"prefix": prefix},
        )


def _wipe_user(session: Session, user_id: str) -> None:
    for table in reversed(MEMORY_TABLES):  # what refers, before what is referred to
        session.execute(
            text(f"DELETE FROM {table} WHERE user_id = :user_id"),  # noqa: S608 — a constant
            {"user_id": user_id},
        )


class PgEvalHarness:
    """The harnesses' store operations. Obtain it from
    ``PgCrossUserStore.eval_harness()``."""

    def __init__(self, across_users: Callable[[], AbstractContextManager[Session]]) -> None:
        # The way across users, given by the cross-user store and by nothing else.
        self._across_users = across_users

    # -- one user ----------------------------------------------------------------------

    def wipe_user(self, user_id: str) -> None:
        """DESTROY every row this user owns."""
        user = require_user(user_id)
        with user_scope(user) as session:
            _wipe_user(session, user)

    def reset_access_stats(self, user_id: str) -> None:
        """Put the user's access counts back to zero and each last-accessed time
        back to when the row was first seen (recall reinforces both as a side
        effect)."""
        user = require_user(user_id)
        with user_scope(user) as session:
            for table, first_seen in _ACCESS_STATS:
                session.execute(
                    text(
                        f"UPDATE {table} SET access_count = 0, last_accessed = {first_seen} "  # noqa: S608
                        "WHERE user_id = :user_id"
                    ),
                    {"user_id": user},
                )

    def live_facts_about(self, user_id: str, channel: str) -> list[dict[str, Any]]:
        """The user's live facts in `channel`, by claim, each with the names of the
        entities it is about (``claim``, ``about``)."""
        user = require_user(user_id)
        with user_scope(user) as session:
            return _rows(session, _LIVE_FACTS_ABOUT, {"user_id": user, "channel": channel})

    # -- channels and seeds --------------------------------------------------------

    def wipe_channel_prefix(self, prefix: str) -> None:
        """DESTROY every row whose channel starts with `prefix`, for every user. A
        prefix that is not of eval channels is refused (``eval_prefix``)."""
        prefix = eval_prefix(prefix)
        with self._across_users() as session:
            _wipe_prefix(session, prefix)

    def seed_conversation(self, conv_id: str, channel: str, user_id: str | None = None) -> None:
        """Create (or reuse) the user's conversation, in `channel`."""
        user = require_user(user_id)
        with user_scope(user) as session:
            session.execute(_SEED_CONVERSATION, {"user_id": user, "id": conv_id, "channel": channel})

    def seed_outcome(
        self, conv_id: str, success: bool, task_type: str, channel: str,
        user_id: str | None = None,
    ) -> None:
        """Record the conversation's outcome, which pattern detection gates on, in
        place of any it had. The conversation already says which channel it is in,
        so `channel` is not stored again."""
        user = require_user(user_id)
        with user_scope(user) as session:
            session.execute(_SEED_OUTCOME, {
                "user_id": user, "id": conv_id, "success": bool(success), "task_type": task_type,
            })

    def channel_contents(self, channel: str) -> tuple[list[Any], list[Any], list[Any]]:
        """Everything consolidation stored in `channel`, for every user: facts
        (``c`` claim, ``st`` source turn id), entities (``id``, ``n`` name, ``a``
        aliases) and relationships between them (``src``, ``t`` predicate, ``tgt``)."""
        with self._across_users() as session:
            params = {"channel": channel}
            return (
                _rows(session, _CHANNEL_FACTS, params),
                _rows(session, _CHANNEL_ENTITIES, params),
                _rows(session, _CHANNEL_RELATIONSHIPS, params),
            )

    def learned_strategy(self, channel: str) -> Any | None:
        """A strategy learned from a conversation in `channel` (``tools``, ``d``
        description), if any: the earliest, when there are several."""
        with self._across_users() as session:
            found = session.execute(_LEARNED_STRATEGY, {"channel": channel}).mappings().first()
            return dict(found) if found is not None else None

    def wipe_eval_run(self, prefix: str, user_id: str, tool_names: list[str]) -> None:
        """DESTROY one consolidation eval run, in one transaction: every row in a
        `prefix` channel, whoever owns it, and every row the eval user owns, its
        tool statistics included. `tool_names` is unused here: the eval user's
        tools go with the rest of its rows, and nobody else's are the run's. A
        prefix that is not of eval channels is refused (``eval_prefix``)."""
        user = require_user(user_id)
        prefix = eval_prefix(prefix)
        with self._across_users() as session:
            _wipe_prefix(session, prefix)
            _wipe_user(session, user)
