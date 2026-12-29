"""Episodic memory: ``memory_conversations`` and ``memory_turns``.

- **Every call names a user** and runs in that user's row-level-security scope.
- **A turn's transcript row and its projection are written in one transaction**
  (``store_turns``): the transcript rows first, then the conversation's row and
  the projection in a savepoint. The transcript is what stores a turn; a
  projection that could not be written is logged and left for later.
- **A turn position is stored once.** Writing a turn's projection at an index
  that is taken (``store_turn``, ``project_turn``) replaces it and keeps its id,
  so the facts drawn from it still point at it. If the text changed, or who spoke
  it, the turn's consolidation mark is cleared, so it is read again.
- **The roster is read from the turns:** who spoke, and under which name last.
- **Search is scoped, and complete.** The scope is part of the query, and a search
  that the index answers short is answered exactly (``nearest_rows``), so fewer
  results than asked for means there were no more.
- **Rows come back without their vector.** Nothing downstream reads it, and it
  is most of a turn's bytes.

``get_conversation_agent_ids`` reads the transcript (``conversation_logs``), not
the projection.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ..connections import get_postgres_session
from ..models import Turn
from ..query_utils import SQLFilterBuilder, convert_all_datetimes, validate_time_window
from . import turn_log
from .scope import user_scope
from .sql import embedder_name, nearest_rows, require_user, similarity, vector_literal

if TYPE_CHECKING:
    from ..audit import MemoryAuditLogger

logger = logging.getLogger(__name__)

# A turn as callers read it: `index`, not the column's name, and no vector.
_TURN_COLUMNS = (
    "id, conversation_id, turn_index AS index, timestamp, role, content, token_count, "
    "channel, user_id, agent_id, agent_name, consolidated_at, archived"
)

_ENSURE_CONVERSATION = text("""
    INSERT INTO memory_conversations (user_id, id, channel, agent_id)
    VALUES (:user_id, :conversation_id, :channel, :agent_id)
    ON CONFLICT (user_id, id) DO UPDATE
       SET agent_id = COALESCE(memory_conversations.agent_id, EXCLUDED.agent_id)
""")

# The vector is kept when it has the size the column was built with (a column
# with no size takes any), and left out otherwise, with no embedder named for it:
# the column is asked, as the transcript row asks its own (``turn_log._APPEND``).
_TAKES_THE_VECTOR = (
    "(SELECT atttypmod FROM pg_attribute"
    " WHERE attrelid = 'memory_turns'::regclass AND attname = 'embedding')"
    " IN (-1, vector_dims(CAST(:embedding AS vector)))"
)
_STORE_TURN = text(f"""
    INSERT INTO memory_turns
        (user_id, id, conversation_id, turn_index, timestamp, role, content, token_count,
         channel, agent_id, agent_name, embedding, embedder)
    VALUES
        (:user_id, :id, :conversation_id, :turn_index, :timestamp, :role, :content, :token_count,
         :channel, :agent_id, :agent_name,
         CASE WHEN {_TAKES_THE_VECTOR} THEN CAST(:embedding AS vector) END,
         CASE WHEN {_TAKES_THE_VECTOR} THEN CAST(:embedder AS text) END)
    ON CONFLICT (user_id, conversation_id, turn_index) DO UPDATE
       SET timestamp = EXCLUDED.timestamp,
           role = EXCLUDED.role,
           token_count = EXCLUDED.token_count,
           channel = EXCLUDED.channel,
           agent_id = EXCLUDED.agent_id,
           agent_name = EXCLUDED.agent_name,
           -- A write that brings no vector, of the same text, keeps the vector the
           -- row holds and the embedder it names (a refusal mark included).
           embedding = CASE WHEN EXCLUDED.embedding IS NULL
                             AND memory_turns.content IS NOT DISTINCT FROM EXCLUDED.content
                            THEN memory_turns.embedding ELSE EXCLUDED.embedding END,
           embedder = CASE WHEN EXCLUDED.embedding IS NULL
                            AND memory_turns.content IS NOT DISTINCT FROM EXCLUDED.content
                           THEN memory_turns.embedder ELSE EXCLUDED.embedder END,
           consolidated_at = CASE WHEN memory_turns.content IS DISTINCT FROM EXCLUDED.content
                                    OR memory_turns.role IS DISTINCT FROM EXCLUDED.role
                                  THEN NULL ELSE memory_turns.consolidated_at END,
           content = EXCLUDED.content
    RETURNING id
""")  # noqa: S608 — the condition is this module's own text; values are bound

_ROSTER = text("""
    SELECT agent_id,
           COALESCE(
               (array_agg(agent_name ORDER BY turn_index DESC)
                    FILTER (WHERE agent_name IS NOT NULL))[1],
               agent_id
           ) AS name
      FROM memory_turns
     WHERE conversation_id = :conversation_id AND agent_id IS NOT NULL
     GROUP BY agent_id
     ORDER BY min(turn_index)
""")

_COUNT_TURNS = text("SELECT count(*) FROM memory_turns WHERE conversation_id = :conversation_id")
_HIGHEST_POSITION = text(
    "SELECT MAX(turn_index) FROM memory_turns WHERE conversation_id = :conversation_id"
)
_DELETE_CONVERSATION = text(
    "DELETE FROM memory_conversations WHERE id = :conversation_id RETURNING id"
)


def _row(mapping: Any) -> dict[str, Any]:
    return dict(mapping)


def project_turn(session: Session, turn: Turn, *, user_id: str, channel: str) -> str:
    """Write memory's projection of `turn`: its ``memory_turns`` row, for `user_id`
    in `channel`, at the place the turn names (``turn.index``). Returns the id
    the row has.

    `session` is in the user's scope, and the conversation's row exists. The same
    turn projected again writes the same row and keeps its id, whether the turn
    was just stored or is read back out of the transcript, so a projection can be
    written again in place. A place that holds another turn keeps that turn's id
    and takes this one's content; the consolidation mark is cleared when the text
    or the speaker changed.

    The row carries the turn's vector when the column takes it. A vector of
    another size than the column was built with is left out, and the row names
    no embedder: it is written without a vector, as the transcript row is, and the
    turn embedding backfill finds it. Written again over a row of the same text,
    a projection that brings no vector (none given, or one left out for its size)
    keeps the vector the row holds and the embedder it names, a refusal mark
    included; one that brings a vector, or another text, writes its own.
    """
    return session.execute(_STORE_TURN, {
        "user_id": user_id,
        "id": turn.id,
        "conversation_id": turn.conversation_id,
        "turn_index": turn.index,
        "timestamp": turn.timestamp,
        "role": turn.role,
        "content": turn.content,
        "token_count": turn.token_count,
        "channel": channel,
        "agent_id": turn.agent_id,
        "agent_name": (turn.metadata or {}).get("agent_name"),
        "embedding": vector_literal(turn.embedding),
        "embedder": embedder_name() if turn.embedding is not None else None,
    }).scalar_one()


class EpisodicMemory:
    """Conversation history: storage and retrieval. See the module docstring."""

    def __init__(self, audit_logger: MemoryAuditLogger | None = None):
        """Args:
            audit_logger: Optional audit logger for operation tracking.
        """
        self._audit_logger = audit_logger

    def store_turns(
        self, turns: Sequence[Turn], user_id: str | None = None, channel: str = "_global",
        agent_id: str | None = None,
    ) -> list[Turn]:
        """Store the turns of one conversation for `user_id` in `channel`: their
        transcript rows and their projection, in one transaction.

        The transcript rows are appended first (``turn_log.append``). The
        conversation's row (created on first sight, its agent the first one
        given) and one projection row per turn follow in a savepoint: if they
        cannot be written, the savepoint is rolled back, the failure is logged,
        and the transaction still commits the transcript rows. This raises only
        when the transcript rows could not be committed, and then nothing was
        written in either place.

        **The position a turn arrives with is ignored.** Places are allocated
        under the conversation's lock, after the highest the conversation holds
        in the transcript or among the user's projected turns. Returns the turns,
        each with its final ``index``.

        A turn the transcript holds already, in this conversation, is given back
        at the place it holds (``turn_log.append``), and its projection is
        written at that place: a projection that is there already is written
        again in place (`project_turn`), so the same turns stored again are
        stored once.
        """
        user = require_user(user_id)
        turns = list(turns)
        if not turns:
            return []
        conversation = {"conversation_id": turns[0].conversation_id}
        with user_scope(user) as session:
            turn_log.append(
                session, turns, user_id=user, channel=channel,
                floor=lambda: session.execute(_HIGHEST_POSITION, conversation).scalar(),
            )
            try:
                with session.begin_nested():
                    session.execute(_ENSURE_CONVERSATION, {
                        **conversation, "user_id": user, "channel": channel, "agent_id": agent_id,
                    })
                    for turn in turns:
                        project_turn(session, turn, user_id=user, channel=channel)
            except Exception as error:  # noqa: BLE001 — the turns are stored once their transcript rows commit
                logger.error(
                    "Turns %s (positions %s to %s of conversation %s) are in the transcript "
                    "and were not projected into memory: %s",
                    ", ".join(turn.id for turn in turns), turns[0].index, turns[-1].index,
                    # The database's own words, without the statement and its values.
                    turns[0].conversation_id, str(getattr(error, "orig", None) or error).strip(),
                )
        return turns

    def store_transcript(
        self, turns: Sequence[Turn], user_id: str | None = None, channel: str = "_global",
    ) -> list[Turn]:
        """Store the turns of one conversation in the transcript alone, at places
        allocated as in `store_turns`: whoever opens the conversation reads them, and
        memory, which holds no copy, neither recalls them nor learns from them."""
        user = require_user(user_id)
        turns = list(turns)
        if not turns:
            return []
        conversation = {"conversation_id": turns[0].conversation_id}
        with user_scope(user) as session:
            return turn_log.append(
                session, turns, user_id=user, channel=channel,
                floor=lambda: session.execute(_HIGHEST_POSITION, conversation).scalar(),
            )

    def store_turn(
        self, turn: Turn, user_id: str | None = None, channel: str = "_global",
        agent_id: str | None = None,
    ) -> None:
        """Write `turn`'s projection for `user_id` in `channel`, at the position it
        names (``turn.index``), creating its conversation on first sight (whose
        agent is the first one given). A turn already held at that position is
        replaced, and `turn.id` is set to the id that position keeps.

        This is the projection alone: the transcript is not written, and no
        position is allocated. `store_turns` is the way to store a turn."""
        user = require_user(user_id)
        with user_scope(user) as session:
            session.execute(_ENSURE_CONVERSATION, {
                "user_id": user, "conversation_id": turn.conversation_id,
                "channel": channel, "agent_id": agent_id,
            })
            turn.id = project_turn(session, turn, user_id=user, channel=channel)

    def get_conversation_roster(
        self, conversation_id: str, user_id: str | None = None,
    ) -> list[dict[str, str]]:
        """The agents that produced turns in a conversation, in order of first
        appearance: ``{"agent_id", "name"}``, the name being the latest one a turn
        carried, or the id when none did."""
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(_ROSTER, {"conversation_id": conversation_id})
            return [{"agent_id": r.agent_id, "name": r.name} for r in rows]

    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        user_id: str | None = None,
        time_window_hours: int | None = None,
        channel: str | None = None,
    ) -> list[dict[str, Any]]:
        """The user's `top_k` turns nearest `query_embedding`, best first, within
        the time window and channel (a named channel includes ``_global``)."""
        filters = SQLFilterBuilder().add_channel_filter(channel)
        if time_window_hours is not None:
            filters.add_custom(
                "timestamp > NOW() - make_interval(hours => :window_hours)",
                window_hours=validate_time_window(time_window_hours),
            )
        with user_scope(require_user(user_id)) as session:
            rows = nearest_rows(
                session,
                table="memory_turns",
                columns="id, content, role, timestamp, channel, conversation_id",
                where=filters.build_inline(),
                params=filters.params,
                embedding=query_embedding,
                limit=top_k,
            )
        for row in rows:
            row["score"] = similarity(row.pop("distance"))
        return rows

    def get_conversation(
        self, conversation_id: str, user_id: str | None = None, channel: str | None = None,
    ) -> list[Turn]:
        """Every turn of a conversation, in order, as ``Turn`` models."""
        filters = SQLFilterBuilder().add_channel_filter(channel)
        query = text(f"""
            SELECT {_TURN_COLUMNS} FROM memory_turns
             WHERE conversation_id = :conversation_id {filters.build_inline()}
             ORDER BY turn_index
        """)  # noqa: S608 — fixed fragments; values are bound
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(
                query, {**filters.params, "conversation_id": conversation_id},
            ).mappings().all()
        return [
            Turn(
                id=r["id"], conversation_id=r["conversation_id"], index=r["index"],
                timestamp=r["timestamp"], role=r["role"], content=r["content"],
                token_count=r["token_count"], channel=r["channel"], agent_id=r["agent_id"],
                metadata={"agent_name": r["agent_name"]} if r["agent_name"] else {},
            )
            for r in rows
        ]

    def delete_conversation(self, conversation_id: str, user_id: str | None = None) -> dict[str, int]:
        """Delete the user's conversation and its turns. Returns the counts
        (``turns``, ``conversation``); another user's conversation is not found and
        not touched. The transcript, Redis and sidecars are the caller's to clear."""
        with user_scope(require_user(user_id)) as session:
            turns = session.execute(_COUNT_TURNS, {"conversation_id": conversation_id}).scalar_one()
            gone = session.execute(_DELETE_CONVERSATION, {"conversation_id": conversation_id}).all()
        return {"turns": int(turns or 0), "conversation": len(gone)}

    def get_conversation_turns(
        self, conversation_id: str, user_id: str, limit: int = 3, order: str = "desc",
    ) -> list[dict[str, Any]]:
        """The first or last `limit` turns of a conversation (capped at 20)."""
        direction = "DESC" if order == "desc" else "ASC"
        query = text(f"""
            SELECT {_TURN_COLUMNS} FROM memory_turns
             WHERE conversation_id = :conversation_id
             ORDER BY turn_index {direction}
             LIMIT :limit
        """)  # noqa: S608 — the direction is one of two constants
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(query, {
                "conversation_id": conversation_id, "limit": max(1, min(int(limit), 20)),
            }).mappings().all()
        return [_row(r) for r in rows]

    def get_turn_by_id(self, turn_id: str, user_id: str) -> dict[str, Any] | None:
        """One turn of the user's, with its conversation id and ISO timestamps, or
        None when there is none (another user's included)."""
        query = text(f"SELECT {_TURN_COLUMNS} FROM memory_turns WHERE id = :turn_id")  # noqa: S608 — constant
        with user_scope(require_user(user_id)) as session:
            row = session.execute(query, {"turn_id": turn_id}).mappings().first()
        return convert_all_datetimes(_row(row)) if row else None

    def get_turns_around(
        self, conversation_id: str, user_id: str, center_index: int, radius: int = 6,
    ) -> list[dict[str, Any]]:
        """The turns within `radius` (at most 20) of `center_index`, oldest first."""
        radius = max(0, min(int(radius), 20))
        query = text(f"""
            SELECT {_TURN_COLUMNS} FROM memory_turns
             WHERE conversation_id = :conversation_id AND turn_index BETWEEN :lo AND :hi
             ORDER BY turn_index
        """)  # noqa: S608 — constant
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(query, {
                "conversation_id": conversation_id,
                "lo": max(0, int(center_index) - radius),
                "hi": int(center_index) + radius,
            }).mappings().all()
        return [convert_all_datetimes(_row(r)) for r in rows]

    def get_recent_turns(
        self, user_id: str, hours: int = 24, limit: int = 50, channel: str | None = None,
    ) -> list[dict[str, Any]]:
        """The user's newest turns across conversations within `hours` (at most a
        year), newest first, at most `limit` (capped at 500)."""
        filters = SQLFilterBuilder().add_channel_filter(channel)
        query = text(f"""
            SELECT id, content, role, timestamp, channel, conversation_id
              FROM memory_turns
             WHERE timestamp > NOW() - make_interval(hours => :hours) {filters.build_inline()}
             ORDER BY timestamp DESC
             LIMIT :limit
        """)  # noqa: S608 — fixed fragments; values are bound
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(query, {
                **filters.params,
                "hours": validate_time_window(hours),
                "limit": max(1, min(int(limit), 500)),
            }).mappings().all()
        return [_row(r) for r in rows]

    def get_conversation_agent_ids(self, conversation_id: str) -> list[str]:
        """Return the distinct producing-agent ids recorded for a conversation.

        Reads the PostgreSQL ``conversation_logs.agent_id`` column (the Phase
        16.1 attribution source of truth), so the result survives process
        restarts and detached chat runs. Assistant turns carry an agent_id;
        user/tool turns are NULL and excluded.
        """
        with get_postgres_session() as session:
            result = session.execute(text("""
                SELECT DISTINCT agent_id
                FROM conversation_logs
                WHERE conversation_id = :conv_id AND agent_id IS NOT NULL
            """), {"conv_id": conversation_id})
            return [row[0] for row in result if row[0]]
