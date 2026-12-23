"""The transcript's writer: the one place a turn's row is appended to
``conversation_logs`` (Decisions.md ADR-6, Memory-Roadmap §1.1).

A turn is written in two places. The **transcript** (``conversation_logs``) is
the record: what history, restore and search read. Memory's **projection** of the
turn (a ``Turn`` node on the graph, a ``memory_turns`` row on PostgreSQL) is what
recall searches and consolidation sweeps. It is derived from the record and can
be rebuilt from it, so a turn is stored when its transcript row commits, and by
nothing else.

``append`` writes the transcript rows. Each store's episodic class calls it from
``store_turns``, in a transaction of its own choosing, and projects the turns
afterwards:

- the graph class commits the transcript first and then writes each ``Turn``
  node, best effort;
- the PostgreSQL twin writes the transcript rows and the projection in one
  transaction, inside the user's scope, the projection in a savepoint.

**Positions are allocated here, under a lock.** A turn's place in its
conversation (``turn_index``) is given out while the transaction holds the
conversation's advisory lock, one past the highest place the conversation has in
the transcript or in the projection. Whatever ``index`` a turn arrives with is
ignored and replaced. A place is therefore written once: the insert is a plain
``INSERT``, and the transcript's unique key on the conversation and the place
stands behind it.

**A row names its turn and its user** (``turn_id``, ``user_id``; Alembic
``0015``): the key of ``memory_turns``, so a transcript row maps to exactly one
projection row, and a turn is in the transcript once.

**A turn the transcript already holds is stored.** Before it gives out places,
``append`` reads which of the turns it was given the user's transcript holds.
One held in this conversation keeps the place it holds and is given back at it,
with nothing inserted, exactly as a turn just written: so the same turns handed
over again (a try whose commit went through unacknowledged, then the next try)
are stored once, at the same places, and what follows a store runs for them. The
new turns of a call take consecutive places after the highest and the held keep
their own, so a call that mixes them need not come back consecutive or ascending.
Refused with a ``ValueError``, before any row is written, and leaving the rows the
transcript has as they are: a turn held in another conversation; a turn held in
this conversation with another role or text than the turn given (the transcript
holds that turn as something else); and the same turn given twice in one call.

**A row carries its turn's vector when the column takes it.** The vector is
derived from the turn, and the record does not wait on it: a vector of another
size than the column's, or one the vector type would refuse (a value that is not
a number, not finite or beyond a 4-byte float, or more values than the type
holds), is left out and the row is written without it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ..models import Turn

# Held until the transaction ends, so the places a writer reads as free are still
# free when its rows are inserted. The key is the conversation as the transcript
# identifies it (its UUID), whoever writes to it and however the id was spelled.
_LOCK_CONVERSATION = text(
    "SELECT pg_advisory_xact_lock("
    "hashtextextended('agentx.turn:' || CAST(CAST(:conversation_id AS uuid) AS text), 0))"
)
_HIGHEST_POSITION = text(
    "SELECT MAX(turn_index) FROM conversation_logs WHERE conversation_id = :conversation_id"
)
# Where the user's transcript holds any of the turns, and whether in this conversation.
_HELD = text("""
    SELECT turn_id, turn_index, conversation_id = CAST(:conversation_id AS uuid) AS here,
           role, content
      FROM conversation_logs
     WHERE user_id = :user_id AND turn_id = ANY(CAST(:turn_ids AS text[]))
""")
# The vector is kept when it has the size the column was built with (a column
# with no size takes any), and left out otherwise: the column is asked, since a
# setting can have changed after the schema was built.
_APPEND = text("""
    INSERT INTO conversation_logs
        (conversation_id, turn_index, timestamp, role, content, token_count, model, metadata,
         embedding, channel, agent_id, user_id, turn_id)
    VALUES
        (:conversation_id, :turn_index, :timestamp, :role, :content, :token_count, :model,
         CAST(:metadata AS JSONB),
         CASE WHEN (SELECT atttypmod FROM pg_attribute
                     WHERE attrelid = 'conversation_logs'::regclass AND attname = 'embedding')
                   IN (-1, vector_dims(CAST(:embedding AS vector)))
              THEN CAST(:embedding AS vector) END,
         :channel, :agent_id, :user_id, :turn_id)
""")


# What pgvector's `vector` type holds: 4-byte floats, at most this many.
_LARGEST_VALUE = 3.4e38
_MOST_VALUES = 16000


def _vector(turn: Turn) -> str | None:
    """The turn's vector as the statement binds it: a JSON array, which is also
    how pgvector reads a vector. None for a turn that has none, and for a vector
    the database would refuse: one with more values than the type holds, or
    with a value that is not a number, not finite, or beyond a 4-byte float."""
    vector = turn.embedding
    if not vector or len(vector) > _MOST_VALUES:
        return None
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        if not abs(value) <= _LARGEST_VALUE:  # also what a NaN fails
            return None
    return json.dumps(vector)


def _said(turn: Turn) -> tuple[str, str]:
    """The role and the text a turn's row is written with."""
    return turn.role, turn.content


def _row(turn: Turn, position: int, user_id: str, channel: str) -> dict[str, Any]:
    role, content = _said(turn)
    return {
        "conversation_id": turn.conversation_id,
        "turn_index": position,
        "timestamp": turn.timestamp,
        "role": role,
        "content": content,
        "token_count": turn.token_count,
        "model": turn.model,
        "metadata": json.dumps(turn.metadata) if turn.metadata else "{}",
        "embedding": _vector(turn),
        "channel": channel,
        "agent_id": turn.agent_id,
        "user_id": user_id,
        "turn_id": turn.id,
    }


def append(
    session: Session,
    turns: Sequence[Turn],
    *,
    user_id: str | None,
    channel: str,
    floor: Callable[[], int | None] | None = None,
) -> list[Turn]:
    """Append `turns` to the transcript as `user_id`'s turns in `channel`, in the
    order given, and return them, each with the place it holds.

    The rows are written in the transaction `session` is in and are stored when
    it commits. All the turns belong to one conversation, each given once; turns
    of more than one, the same turn twice, or a missing user, are refused before
    any statement is sent.

    **The position a turn arrives with is ignored.** Each turn's ``index`` is set
    here to the place it is given: consecutive places in list order, starting one
    past the highest the conversation holds, in the transcript or in memory's
    projection, and at 0 for a conversation that holds nothing. `floor` reports
    the projection's highest place (or None when it has none, or cannot say). It
    is called after the conversation's lock is taken, so what it reads cannot
    change before the rows are in.

    **A turn the transcript already holds is not written again.** One the user's
    transcript holds in this conversation is given back at the place it holds,
    with nothing inserted for it; the others take the places after the
    conversation's highest, as above, so a call that mixes them need not come back
    consecutive or ascending. One held in another conversation, and one held in
    this conversation with another role or text than the turn given, are refused
    with a ``ValueError`` before any row is written.
    """
    turns = list(turns)
    if not turns:
        return []
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("a transcript row needs the id of the user whose turn it is")
    conversations = {turn.conversation_id for turn in turns}
    if len(conversations) != 1:
        raise ValueError(
            f"turns of {len(conversations)} conversations cannot be appended together: "
            "a call stores the turns of one conversation"
        )
    ids = [turn.id for turn in turns]
    if len(set(ids)) != len(ids):
        twice = sorted({turn_id for turn_id in ids if ids.count(turn_id) > 1})
        raise ValueError(
            f"turn {', '.join(twice)} is given more than once: a call gives each turn once"
        )
    conversation = {"conversation_id": turns[0].conversation_id}

    session.execute(_LOCK_CONVERSATION, conversation)
    in_transcript = session.execute(_HIGHEST_POSITION, conversation).scalar()
    in_projection = floor() if floor is not None else None
    position = max(
        -1 if in_transcript is None else int(in_transcript),
        -1 if in_projection is None else int(in_projection),
    )
    held = _held(session, turns, user_id=user_id, conversation=conversation)
    for turn in turns:
        if turn.id in held:
            turn.index = held[turn.id]
            continue
        position += 1
        turn.index = position
        session.execute(_APPEND, _row(turn, position, user_id, channel))
    return turns


def _held(
    session: Session, turns: Sequence[Turn], *, user_id: str, conversation: dict[str, Any],
) -> dict[str, int]:
    """The places the conversation's transcript holds any of `turns` at, by turn
    id. Raises ``ValueError`` when the user's transcript holds one of them in
    another conversation, or in this one with another role or text than the
    turn given."""
    given = {turn.id: turn for turn in turns}
    rows = session.execute(_HELD, {
        **conversation, "user_id": user_id, "turn_ids": list(given),
    }).all()
    for turn_id, _, here, _, _ in rows:
        if not here:
            raise ValueError(
                f"turn {turn_id} is in the transcript of another conversation: "
                "a turn is stored in one conversation"
            )
    held: dict[str, int] = {}
    for turn_id, position, _, role, content in rows:
        if (role, content) != _said(given[turn_id]):
            raise ValueError(
                f"turn {turn_id} is in the transcript of this conversation with another "
                "role or text: a turn is stored as it was said"
            )
        held[turn_id] = int(position)
    return held
