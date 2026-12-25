"""Whole-memory bulk reads and writes for one user: export, import and Extract.

Recall, consolidation and the API reach memory one record or one search at a time,
through the per-type classes. Export, import and Extract move everything a user holds
in a channel scope at once, against one envelope (``portability/schema.py``, version
3), so their store queries live together here. The portability modules keep everything
that isn't a query of this kind: envelope assembly, embedding regeneration, the import
of the transcript's rows, artifacts and receipts.

- **A row is written as exported.** Each family declares, column by column, where a
  value comes from (`_Col`): the file decides, or an absent value leaves what the
  row already has. That covers what the other classes' write methods never take from
  a caller: access counts, first-seen and created times, a fact's superseded and
  forgotten times, a sweep's marks, and an entity's type even where the
  ``entity_types`` setting does not list it.
- **An id is the user's own.** The key of every table is the user and the id, so a
  file that names an id another user holds writes this user's row and touches
  nothing else.
- **Nothing is minted for a link.** A fact about an entity the user does not have,
  or a strategy that succeeded in a conversation they do not have, is written
  without that link.
- **A wipe deletes what the export reads.** Turns and tool calls go by their own
  channel, as the export and the count read them. A conversation of the channel
  that still holds a turn of another channel is not deleted with it: it leaves
  for that channel, and what it mentions there stays with it. What goes and is in no
  export is a link that a record of another channel has to one of these.
- **A transcript row goes by its own channel as well**, whatever other channels its
  conversation is in. An export holds the rows of the conversations the user's memory
  holds, the user's own and those that name nobody (written before a row named its
  user). A row of another conversation is in no export, and Extract leaves it.
- **Extract's wipe takes what its artifact holds, or nothing.** The transaction that
  deletes the channels, memory and transcript, first reads them again, and sees them as
  they are at one moment: the caller holds the artifact to that, record by record. What
  is written after that moment stays, or stops the wipe.
- **A tool call is one row.** It carries its input, output and error. A file
  exported by a release whose memory ran on the graph store has each call twice
  (``tool_invocations``, ``pg_tool_invocations``) and `_tool_calls` joins them.
- **A fact carries the conversations it was drawn from** (``conversation_ids``),
  as a procedure and a strategy carry theirs.
- **A place in a conversation holds one turn, and the place is the transcript's.**
  The next turn of a conversation is numbered from the transcript and stored over
  what holds its place, so an import moves no turn. A file can hold two turns under
  one index: one is kept, the turn the file's transcript holds at that place, else
  the later (`_placed`), and the log says how many were left out.
"""

from __future__ import annotations

import json
import logging
import re
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from ..connections import get_postgres_session
from ..models import compute_claim_hash, storable_json, storable_text
from . import turn_log
from .scope import enter_user_scope, leave_scope, user_scope
from .sql import embedder_name, require_user, vector_literal
from .turn_log import THEIRS

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from ..portability.schema import MemoryExport

logger = logging.getLogger(__name__)

# The kinds of relationship an import creates between two entities: a plain name, and
# not one of the names that say how the memory itself is built (an entity that "has"
# an entity, or is "about" one, would be read as structure).
_RELATIONSHIP_KIND = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STRUCTURAL_KINDS = frozenset({
    "ABOUT", "DERIVED_FROM", "DISTILLED_FROM", "FAILED_IN", "FOLLOWED_BY", "HAS_CONVERSATION",
    "HAS_ENTITY", "HAS_EXPERTISE", "HAS_FACT", "HAS_GOAL", "HAS_PREFERENCE", "HAS_PROCEDURE",
    "HAS_STRATEGY", "HAS_TURN", "INTERESTED_IN", "INVOKED", "MENTIONS", "PARTICIPATED_IN",
    "RESULTED_IN", "SUBGOAL_OF", "SUCCEEDED_IN", "SUPERSEDES", "USED_TOOL", "USES_TOOL",
})

# Rows per statement on the way in: each row carries a 1024-number vector as text.
_BATCH = 200


# -- scope -------------------------------------------------------------------

def _named(channel: str | list[str] | None) -> list[str] | None:
    """The channels a caller names, or None for every channel: no channel, an empty
    list and ``_all`` all mean that."""
    if channel is None or channel == "_all":
        return None
    channels = [channel] if isinstance(channel, str) else list(channel)
    return None if not channels or "_all" in channels else channels


def _scope(column: str, channels: list[str] | None, *, include_global: bool) -> str:
    """A channel condition on `column` (the caller's own name, never input): every
    channel when none is named, else the named ones, with ``_global`` when it rides
    along. The channels bind as ``:channels``."""
    if channels is None:
        return "TRUE"
    named = f"{column} = ANY(CAST(:channels AS text[]))"
    return f"({named} OR {column} = '_global')" if include_global else named


def _edge_scope(one: str, other: str, channels: list[str] | None, *, include_global: bool) -> str:
    """The scope of an edge, by the channel columns of its two ends: either end in
    the named channels, or, where ``_global`` rides along with them, both ends in
    what is read.

    Deleting a channel's entities takes every edge that touches one, so the export that
    precedes a wipe has to hold them all, and the count Extract verifies has to count
    the same ones. Where more rides along than was named, an edge between two records
    that both ride is in the file too. What relates a ``_global`` record to a third
    channel is not: it would tell of a channel nobody asked for."""
    if channels is None:
        return "TRUE"
    either = (f"{_scope(one, channels, include_global=False)} "
              f"OR {_scope(other, channels, include_global=False)}")
    if not include_global:
        return f"({either})"
    both = (f"{_scope(one, channels, include_global=True)} "
            f"AND {_scope(other, channels, include_global=True)}")
    return f"({either} OR ({both}))"


# The two edge families of the envelope: what is read of an edge, the tables of its
# two ends, and what makes a row of `memory_edges` one of the family. Both ends are
# rows of the user's own: the joins see no others.
_EDGES = {
    "entity_relationships": (
        "e.src_id AS source_id, e.dst_id AS target_id, e.rel, NULLIF(e.predicate, '') AS type, "
        "e.confidence, e.channel, e.created_at, e.props",
        "memory_entities one, memory_entities other",
        "e.src_type = 'entity' AND e.dst_type = 'entity'",
    ),
    "entity_mentions": (
        "e.src_id AS conversation_id, e.dst_id AS entity_id, e.channel, e.created_at",
        "memory_conversations one, memory_entities other",
        "e.src_type = 'conversation' AND e.dst_type = 'entity' AND e.rel = 'MENTIONS'",
    ),
}
_EDGE_ENDS = "one.user_id = e.user_id AND one.id = e.src_id AND other.user_id = e.user_id AND other.id = e.dst_id"


def _edges_where(family: str, channels: list[str] | None, *, include_global: bool) -> tuple[str, str, str]:
    """A family's columns, the tables of its ends, and the condition that picks its
    edges under a scope: one text for the export, the count Extract verifies, and
    what a wipe deletes."""
    columns, ends, kind = _EDGES[family]
    scope = _edge_scope("one.channel", "other.channel", channels, include_global=include_global)
    return columns, ends, f"{_EDGE_ENDS} AND {kind} AND {scope}"


def _edge_selects(channels: list[str] | None, *, include_global: bool) -> dict[str, str]:
    """The select of each edge family under a scope."""
    out = {}
    for family in _EDGES:
        columns, ends, where = _edges_where(family, channels, include_global=include_global)
        out[family] = f"SELECT {columns} FROM memory_edges e, {ends} WHERE {where}"  # noqa: S608 — constants
    return out


# The families whose rows carry a channel of their own, in the envelope's names.
_FAMILY_TABLES = (
    ("conversations", "memory_conversations"), ("turns", "memory_turns"),
    ("entities", "memory_entities"), ("facts", "memory_facts"), ("goals", "memory_goals"),
    ("strategies", "memory_strategies"), ("procedures", "memory_procedures"),
    ("tool_invocations", "memory_tool_invocations"),
)

# Whether the user's memory holds a transcript row's conversation (asked in the user's
# scope, which sees no one else's).
_IN_MEMORY = """EXISTS (SELECT 1 FROM memory_conversations held
                         WHERE held.id = CAST(conversation_logs.conversation_id AS text))"""


def _holds_something(alias: str) -> str:
    """Whether a turn or a tool call is in the conversation `alias` names."""
    return f"""(EXISTS (SELECT 1 FROM memory_turns t
                         WHERE t.user_id = {alias}.user_id AND t.conversation_id = {alias}.id)
                OR EXISTS (SELECT 1 FROM memory_tool_invocations i
                            WHERE i.user_id = {alias}.user_id AND i.conversation_id = {alias}.id))"""  # noqa: S608 — constants


def _linked(rel: str, src_type: str, dst_type: str, alias: str) -> str:
    """A sub-select: the ids at the far end of `alias`'s edges of one kind, in order."""
    return f"""COALESCE((
        SELECT array_agg(e.dst_id ORDER BY e.dst_id COLLATE "C") FROM memory_edges e
         WHERE e.user_id = {alias}.user_id AND e.src_type = '{src_type}' AND e.src_id = {alias}.id
           AND e.rel = '{rel}' AND e.dst_type = '{dst_type}'), CAST('{{}}' AS text[]))"""  # noqa: S608 — constants


def _rows(session: Session, statement: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    """A select's rows as the envelope holds them: no key for an absent value, and
    a vector as a list of numbers."""
    out = []
    for row in session.execute(text(statement), params).mappings():
        item = {key: value for key, value in row.items() if value is not None}
        if isinstance(item.get("embedding"), str):
            item["embedding"] = json.loads(item["embedding"])
        out.append(item)
    return out


def _deleted(session: Session, table: str, where: str, params: dict[str, Any]) -> int:
    statement = text(
        f"WITH gone AS (DELETE FROM {table} WHERE {where} RETURNING 1) SELECT count(*) FROM gone"  # noqa: S608
    )
    return int(session.execute(statement, params).scalar_one())


# -- import: where each column's value comes from ----------------------------

_TS, _TEXT, _INT, _REAL, _BOOL, _LIST, _JSON = (
    "timestamptz", "text", "integer", "double precision", "boolean", "text[]", "jsonb",
)


@dataclass(frozen=True)
class _Col:
    """One column of a family, and where an import takes its value from. The file
    decides, unless `keep`: then an absent value leaves what the row already has (a
    time an older file lacks, a sweep's mark, a flag only this store keeps)."""

    name: str                    # the table's column
    sql_type: str
    key: str | None = None       # the envelope's key, where it is not the column's name
    keep: bool = False
    default: str | None = None   # SQL for an absent value, where the column needs one

    def value(self, existing: str | None) -> str:
        parts = [f"r.{self.name}"]
        if self.keep and existing:
            parts.append(f"{existing}.{self.name}")
        if self.default:
            parts.append(self.default)
        return parts[0] if len(parts) == 1 else f"COALESCE({', '.join(parts)})"


@dataclass(frozen=True)
class _Family:
    """A table an import writes by id: its columns, and the keys a row cannot do
    without. Two statements are made from it, one for the rows that exist and one
    for the rest. ``INSERT … ON CONFLICT DO UPDATE`` cannot be the one statement:
    its update sees the row as proposed, the defaults already standing where the
    file said nothing, so "absent leaves the row's own" could not be told apart."""

    table: str
    columns: tuple[_Col, ...]
    needs: tuple[str, ...] = ()
    vector: bool = True          # the table holds a vector and the model that made it

    def statements(self) -> tuple[str, str]:
        record = ", ".join(["id text", *(f"{c.name} {c.sql_type}" for c in self.columns),
                            *(["embedding text"] if self.vector else [])])
        rows = f"jsonb_to_recordset(CAST(:rows AS jsonb)) AS r({record})"
        made_by = "CASE WHEN r.embedding IS NULL THEN NULL ELSE :embedder END"
        sets = [f"{c.name} = {c.value('t')}" for c in self.columns]
        names = ["user_id", "id", *(c.name for c in self.columns)]
        values = [":user_id", "r.id", *(c.value(None) for c in self.columns)]
        if self.vector:
            sets += ["embedding = CAST(r.embedding AS vector)", f"embedder = {made_by}"]
            names += ["embedding", "embedder"]
            values += ["CAST(r.embedding AS vector)", made_by]
        update = f"UPDATE {self.table} AS t SET {', '.join(sets)} FROM {rows} WHERE t.id = r.id"  # noqa: S608
        insert = (
            f"INSERT INTO {self.table} ({', '.join(names)}) SELECT {', '.join(values)} FROM {rows} "  # noqa: S608
            "ON CONFLICT (user_id, id) DO NOTHING RETURNING 1"
        )
        return update, insert


_NOW = "NOW()"
_NO_LIST = "CAST('{}' AS text[])"
_NO_OBJECT = "CAST('{}' AS jsonb)"
_CHANNEL = _Col("channel", _TEXT, default="'_global'")

_CONVERSATIONS = _Family("memory_conversations", (
    _CHANNEL,
    _Col("agent_id", _TEXT),
    _Col("started_at", _TS, keep=True, default=_NOW),
    _Col("consolidated", _TS, keep=True),
    _Col("self_consolidated", _TS, keep=True),
    _Col("archived", _BOOL, keep=True, default="FALSE"),
    _Col("patterns_extracted", _BOOL, keep=True, default="FALSE"),
    _Col("outcome_success", _BOOL, keep=True),
    _Col("outcome_task_type", _TEXT, keep=True),
), vector=False)

_TURNS = _Family("memory_turns", (
    _Col("conversation_id", _TEXT),
    _Col("turn_index", _INT, key="index"),
    _Col("timestamp", _TS, keep=True, default=_NOW),
    _Col("role", _TEXT),
    _Col("content", _TEXT),
    _Col("token_count", _INT),
    _CHANNEL,
    _Col("agent_id", _TEXT),
    _Col("agent_name", _TEXT),
    _Col("archived", _BOOL, keep=True, default="FALSE"),
    # One mark per turn (Alembic 0013). The envelope names it by the sweep that set
    # it; `_placed` puts the one that is this turn's under this key.
    _Col("consolidated_at", _TS, keep=True),
), needs=("conversation_id", "role", "content"))

_ENTITIES = _Family("memory_entities", (
    _Col("name", _TEXT),
    _Col("type", _TEXT),
    _Col("aliases", _LIST, default=_NO_LIST),
    _Col("description", _TEXT),
    _Col("salience", _REAL, default="0.5"),
    _Col("properties", _JSON, default=_NO_OBJECT),
    _CHANNEL,
    _Col("first_seen", _TS, keep=True, default=_NOW),
    _Col("last_accessed", _TS, keep=True, default=_NOW),
    _Col("access_count", _INT, default="0"),
    _Col("promoted_from", _LIST, default=_NO_LIST),
    _Col("promoted_at", _TS),
    _Col("last_promoted", _TS),
), needs=("name", "type"))

_FACTS = _Family("memory_facts", (
    _Col("claim", _TEXT),
    _Col("claim_hash", _TEXT),
    _Col("confidence", _REAL, default="0.8"),
    _Col("source", _TEXT, default="'extraction'"),
    _Col("source_turn_id", _TEXT),
    _CHANNEL,
    _Col("created_at", _TS, keep=True, default=_NOW),
    _Col("last_accessed", _TS, keep=True, default=_NOW),
    _Col("access_count", _INT, default="0"),
    _Col("salience", _REAL, default="0.5"),
    _Col("temporal_context", _TEXT),
    # The file is the authority for a fact's state: absent means not superseded and
    # not forgotten, so a file made before either restores the fact.
    _Col("superseded_at", _TS),
    _Col("superseded_by_id", _TEXT),
    _Col("supersedes_id", _TEXT),
    _Col("flagged_for_review", _BOOL, default="FALSE"),
    _Col("forgotten_at", _TS),
    _Col("promoted_from", _LIST, default=_NO_LIST),
    _Col("promoted_at", _TS),
    _Col("last_promoted", _TS),
), needs=("claim",))

# A goal's parent is written apart, once every goal of the file exists: the table's
# own foreign key wants the parent first.
_GOALS = _Family("memory_goals", (
    _Col("description", _TEXT),
    _Col("status", _TEXT, default="'active'"),
    _Col("priority", _INT, default="3"),
    _CHANNEL,
    _Col("conversation_id", _TEXT),
    _Col("created_at", _TS, keep=True, default=_NOW),
    _Col("deadline", _TS),
    _Col("completed_at", _TS),
    _Col("result", _TEXT),
), needs=("description",))

_STRATEGIES = _Family("memory_strategies", (
    _Col("description", _TEXT),
    _Col("context_pattern", _TEXT, default="''"),
    _Col("tool_sequence", _LIST, default=_NO_LIST),
    _Col("success_count", _INT, default="0"),
    _Col("failure_count", _INT, default="0"),
    _CHANNEL,
    _Col("created_at", _TS, keep=True, default=_NOW),
    _Col("last_used", _TS),
), needs=("description",))

_PROCEDURES = _Family("memory_procedures", (
    _Col("trigger", _TEXT),
    _Col("trigger_features", _JSON, default=_NO_OBJECT),
    _Col("body", _TEXT),
    _Col("rationale", _TEXT, default="''"),
    _CHANNEL,
    _Col("agent_id", _TEXT),
    _Col("strength", _INT, default="1"),
    _Col("evidence_refs", _LIST, default=_NO_LIST),
    _Col("signal_kinds", _LIST, default=_NO_LIST),
    _Col("created_at", _TS, keep=True, default=_NOW),
    _Col("last_reinforced", _TS, keep=True, default=_NOW),
), needs=("trigger", "body"))


def _vector(value: Any) -> str | None:
    """A row's vector as the statements take it, or None where the row has none: a
    list of numbers, and nothing else, is a vector."""
    if not isinstance(value, list) or not value:
        return None
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        return None
    return vector_literal(value)


# What an integer column and a double precision column take.
_INT_LIMIT, _REAL_LIMIT = 2**31, 1e308


def _coerced(value: Any, sql_type: str) -> Any:
    """A file's value as its column can take it, or None where it cannot. A file is
    not this build's own output only: a value of the wrong kind (a word where a
    number belongs) would otherwise fail the statement, and with it the whole
    import. A text that is not a time still does: the file is
    broken, and an import is all of it or none."""
    if value is None:
        return None
    if sql_type == _TEXT:
        if isinstance(value, str):
            return storable_text(value)
        return json.dumps(value, default=str, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
    if sql_type in (_INT, _REAL):
        # A number its column cannot hold is no number here: a count past what the
        # column takes, an infinity, or NaN (which is under no limit).
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if sql_type == _INT:
            return int(value) if abs(value) < _INT_LIMIT else None
        return float(value) if abs(value) < _REAL_LIMIT else None
    if sql_type == _BOOL:
        return value if isinstance(value, bool) else None
    if sql_type == _TS:
        return value if isinstance(value, str) else (value.isoformat() if hasattr(value, "isoformat") else None)
    if sql_type == _LIST:
        return [storable_text(item) for item in value if isinstance(item, str)] if isinstance(value, list) else None
    # A JSON column holds an object. A file may hold one as JSON text.
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return storable_json(value) if isinstance(value, dict) else None


def _prepared(family: _Family, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """The rows as the family's statements take them, and how many were left out: a
    row with no text id, or without a text its table cannot do without. Where an id
    comes twice the later row stands, as it would written row by row."""
    by_id: dict[str, dict[str, Any]] = {}
    left_out = 0
    for row in rows:
        if not isinstance(row.get("id"), str) or any(not isinstance(row.get(key), str) for key in family.needs):
            left_out += 1
            continue
        out: dict[str, Any] = {"id": row["id"]}
        for col in family.columns:
            out[col.name] = _coerced(row.get(col.key or col.name), col.sql_type)
        if family.vector:
            out["embedding"] = _vector(row.get("embedding"))
        by_id[row["id"]] = out
    return list(by_id.values()), left_out


def _batches(rows: list[dict[str, Any]]) -> list[str]:
    return [json.dumps(rows[start:start + _BATCH], default=str) for start in range(0, len(rows), _BATCH)]


def _placed(rows: list[dict[str, Any]], transcript: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """The file's turns, each with its one mark and one to a place, and how many
    were left out for want of a place.

    A turn's mark is the sweep's for its role (``self_consolidated`` for an
    assistant's turn, ``consolidated`` for any other). The table holds one turn per
    place in a conversation; a file may hold more. The place is the transcript's: the
    next turn of a conversation is numbered from the transcript and stored over
    what holds its place, so a turn is never moved to make room for another. Where
    a file holds more than one turn under an index, one is kept: the turn that says
    what the file's transcript says at that place, else the latest, by time and
    then id. Only a turn the table can hold is one of them: a turn without a role
    or a content is left to `_prepared`, and never takes a place from one that has
    them. A turn with no index, or one past what the column takes, has no place."""
    said = {(row.get("conversation_id"), row.get("turn_index")): row.get("content") for row in transcript}

    def rank(turn: dict[str, Any]) -> tuple[bool, float, str]:
        wanted = said.get((turn["conversation_id"], turn["index"]))
        return (wanted is not None and turn.get("content") == wanted,
                _seconds(turn.get("timestamp")) or 0.0, turn["id"])

    turns: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        mark = row.get("self_consolidated") if row.get("role") == "assistant" else row.get("consolidated")
        turn = {**row, "consolidated_at": mark}
        if isinstance(turn.get("id"), str) and all(isinstance(turn.get(key), str) for key in _TURNS.needs):
            by_id[turn["id"]] = turn  # the later row of an id stands, as in `_prepared`
        else:
            turns.append(turn)  # `_prepared` leaves it out, and says so
    held: dict[tuple[str, int], dict[str, Any]] = {}
    left_out = 0
    for turn in by_id.values():
        index = turn.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or abs(index) >= _INT_LIMIT:
            left_out += 1
            continue
        other = held.setdefault((turn["conversation_id"], index), turn)
        if other is not turn:
            left_out += 1
            held[(turn["conversation_id"], index)] = max(other, turn, key=rank)
    return turns + list(held.values()), left_out


# How far apart the two records of one call may be stamped in a file that holds it
# twice: each was stamped by its own database's clock.
_PAIRED_WITHIN_S = 60.0


def _seconds(value: Any) -> float | None:
    """A file's timestamp in seconds, or None where it is not one."""
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return (stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)).timestamp()


def _tool_calls(export: MemoryExport) -> tuple[list[dict[str, Any]], int]:
    """One row per tool call, as the table takes it, and how many were left out.

    An export holds a call whole. A file exported by a release whose memory ran on the
    graph store holds it twice: thin in ``tool_invocations``, and with its input,
    output and error in ``pg_tool_invocations`` (that release's audit table). The
    second list also has calls the first lacks (those of a conversation's first
    exchange), so the two cannot be paired by counting. A call's audit row is the one of its
    conversation and tool with the same outcome and latency that is nearest in
    time, within a minute. A record with no partner is a call as it is, from either
    list. A call with no conversation, tool or time is left out: a second import
    could not tell it from itself."""
    audit: dict[tuple[Any, Any], list[tuple[float, dict[str, Any]]]] = {}
    unstamped = []
    for row in export.pg_tool_invocations:
        then = _seconds(row.get("timestamp"))
        if then is None:
            unstamped.append(row)
        else:
            audit.setdefault((row.get("conversation_id"), row.get("tool_name")), []).append((then, row))
    for stamped in audit.values():
        stamped.sort(key=lambda pair: pair[0])
    paired: set[int] = set()
    calls = []
    for row in sorted(export.tool_invocations, key=lambda row: _seconds(row.get("timestamp")) or 0.0):
        partner: dict[str, Any] = {}
        at = _seconds(row.get("timestamp"))
        if at is not None:
            stamped = audit.get((row.get("conversation_id"), row.get("tool_name")), [])
            nearest = _PAIRED_WITHIN_S
            for then, candidate in stamped[bisect_left(stamped, at - _PAIRED_WITHIN_S, key=lambda pair: pair[0]):]:
                if then > at + _PAIRED_WITHIN_S:
                    break
                if (id(candidate) not in paired and abs(then - at) < nearest
                        and candidate.get("success") == row.get("success")
                        and candidate.get("latency_ms") == row.get("latency_ms")):
                    partner, nearest = candidate, abs(then - at)
            if partner:
                paired.add(id(partner))
        calls.append({**{key: partner.get(key) for key in ("tool_input", "tool_output", "error_message")}, **row})
    calls += [row for stamped in audit.values() for _, row in stamped if id(row) not in paired] + unstamped

    by_key: dict[tuple[str, str, int | None, str], dict[str, Any]] = {}
    left_out = 0
    for row in calls:
        conversation, tool, stamp = row.get("conversation_id"), row.get("tool_name"), row.get("timestamp")
        if not (isinstance(conversation, str) and isinstance(tool, str) and isinstance(stamp, str)):
            left_out += 1
            continue
        place = _coerced(row.get("turn_index"), _INT)
        by_key[(conversation, tool, place, stamp)] = {
            "conversation_id": conversation, "tool_name": tool, "turn_index": place, "timestamp": stamp,
            "tool_input": storable_json(row.get("tool_input")), "tool_output": storable_json(row.get("tool_output")),
            "success": _coerced(row.get("success"), _BOOL), "latency_ms": _coerced(row.get("latency_ms"), _INT),
            "error_message": _coerced(row.get("error_message"), _TEXT), "channel": _coerced(row.get("channel"), _TEXT),
        }
    return list(by_key.values()), left_out


# The keys of an exported relationship that are columns here, not properties.
_EDGE_COLUMNS = frozenset({"source_id", "target_id", "rel", "type", "confidence", "channel", "created_at"})


def _relationships(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """The file's relationships as the statements take them, one per source, target,
    kind and meaning, and how many were left out: those without two ends,
    and those whose kind an import does not create."""
    by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    left_out = 0
    for row in rows:
        source, target, rel = row.get("source_id"), row.get("target_id"), row.get("rel") or "RELATES_TO"
        if not (isinstance(source, str) and isinstance(target, str) and isinstance(rel, str)
                and _RELATIONSHIP_KIND.fullmatch(rel) and rel not in _STRUCTURAL_KINDS):
            left_out += 1
            continue
        meaning = row.get("type")
        if meaning is not None and not isinstance(meaning, str):
            meaning = json.dumps(meaning, default=str, sort_keys=True)
        by_key[(source, target, rel, meaning or "")] = {
            "source_id": source, "target_id": target, "rel": rel, "predicate": storable_text(meaning or ""),
            "confidence": _coerced(row.get("confidence"), _REAL), "channel": _coerced(row.get("channel"), _TEXT),
            "created_at": _coerced(row.get("created_at"), _TS),
            "props": storable_json({key: value for key, value in row.items() if key not in _EDGE_COLUMNS}),
        }
    return list(by_key.values()), left_out


# A turn's conversation, where neither the file nor the store has it: it takes the
# channel of its earliest turn.
_MINT_CONVERSATIONS = text("""
    INSERT INTO memory_conversations (user_id, id, channel)
    SELECT :user_id, r.conversation_id, (array_agg(COALESCE(r.channel, '_global') ORDER BY r.turn_index))[1]
      FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(conversation_id text, channel text, turn_index integer)
     GROUP BY r.conversation_id
    ON CONFLICT (user_id, id) DO NOTHING
""")

# A place the store already holds under another id, or a turn of the file that
# it holds at another place. Asked before the turns are written, so that it is
# said as what it is and not as a broken constraint. Each row is asked about on
# its own: an import moves no turn, so what one statement writes cannot change the
# answer for the next.
_PLACE_TAKEN = text("""
    WITH named AS (
        SELECT * FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(id text, conversation_id text, turn_index integer)
    )
    SELECT r.conversation_id, r.turn_index, FALSE AS moved
      FROM named r
      JOIN memory_turns t ON t.conversation_id = r.conversation_id AND t.turn_index = r.turn_index AND t.id <> r.id
    UNION ALL
    SELECT r.conversation_id, r.turn_index, TRUE
      FROM named r
      JOIN memory_turns t ON t.id = r.id AND (t.conversation_id <> r.conversation_id OR t.turn_index <> r.turn_index)
     LIMIT 1
""")

_SET_PARENTS = text("""
    UPDATE memory_goals AS g
       SET parent_goal_id = (SELECT p.id FROM memory_goals p
                              WHERE p.user_id = g.user_id AND p.id = r.parent_goal_id AND p.id <> g.id)
      FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(id text, parent_goal_id text)
     WHERE g.id = r.id
""")

# A helper key's links: from a row of the file to each record its key names, where
# that record is the user's.
_LINK = """
    INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel)
    SELECT s.user_id, '{src_type}', s.id, '{rel}', '{dst_type}', d.id, s.channel
      FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(id text, ids text[])
      JOIN {src_table} s ON s.id = r.id
      JOIN {dst_table} d ON d.user_id = s.user_id AND d.id = ANY(r.ids)
    ON CONFLICT DO NOTHING
"""
# (the envelope's key, the kind of edge, the far end's type and table)
_FACT_LINKS = (("entity_ids", "ABOUT", "entity", "memory_entities"),
               ("conversation_ids", "DERIVED_FROM", "conversation", "memory_conversations"))
_STRATEGY_LINKS = (("succeeded_in", "SUCCEEDED_IN", "conversation", "memory_conversations"),
                   ("failed_in", "FAILED_IN", "conversation", "memory_conversations"))
_PROCEDURE_LINKS = (("conversation_ids", "DISTILLED_FROM", "conversation", "memory_conversations"),)

_TOOL_CALL_ROWS = """
    jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(
        conversation_id text, turn_index integer, timestamp timestamptz, tool_name text, tool_input jsonb,
        tool_output jsonb, success boolean, latency_ms integer, error_message text, channel text)
"""
# A call has no id. One is the same call when its conversation, tool, turn and time
# are.
_INSERT_TOOL_CALLS = text(f"""
    INSERT INTO memory_tool_invocations
        (user_id, conversation_id, turn_index, timestamp, tool_name, tool_input, tool_output, success,
         latency_ms, error_message, channel)
    SELECT c.user_id, c.id, r.turn_index, r.timestamp, r.tool_name, r.tool_input, r.tool_output, r.success,
           r.latency_ms, r.error_message, COALESCE(r.channel, c.channel)
      FROM {_TOOL_CALL_ROWS}
      JOIN memory_conversations c ON c.id = r.conversation_id
     WHERE NOT EXISTS (
           SELECT 1 FROM memory_tool_invocations i
            WHERE i.user_id = c.user_id AND i.conversation_id = c.id AND i.tool_name = r.tool_name
              AND i.turn_index IS NOT DISTINCT FROM r.turn_index AND i.timestamp = r.timestamp)
    RETURNING 1
""")  # noqa: S608 — constants

# The calls of a file that the store can hold: those of a conversation the user has.
_COUNT_TOOL_CALLS = text(f"""
    SELECT count(*) FROM {_TOOL_CALL_ROWS} JOIN memory_conversations c ON c.id = r.conversation_id
""")  # noqa: S608 — constants

_RELATIONSHIP_ROWS = """
    jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(
        source_id text, target_id text, rel text, predicate text, confidence double precision,
        channel text, created_at timestamptz, props jsonb)
"""
# What is there is written first, then what is missing is made: two statements for
# the reason `_Family` gives.
_UPDATE_RELATIONSHIPS = text(f"""
    UPDATE memory_edges AS e
       SET confidence = r.confidence, props = COALESCE(r.props, CAST('{{}}' AS jsonb)),
           channel = COALESCE(r.channel, e.channel), created_at = COALESCE(r.created_at, e.created_at)
      FROM {_RELATIONSHIP_ROWS}
     WHERE e.src_type = 'entity' AND e.dst_type = 'entity' AND e.src_id = r.source_id
       AND e.dst_id = r.target_id AND e.rel = r.rel AND e.predicate = r.predicate
""")  # noqa: S608 — constants
_INSERT_RELATIONSHIPS = text(f"""
    INSERT INTO memory_edges
        (user_id, src_type, src_id, rel, predicate, dst_type, dst_id, channel, confidence, props, created_at)
    SELECT s.user_id, 'entity', s.id, r.rel, r.predicate, 'entity', t.id, COALESCE(r.channel, s.channel),
           r.confidence, COALESCE(r.props, CAST('{{}}' AS jsonb)), COALESCE(r.created_at, NOW())
      FROM {_RELATIONSHIP_ROWS}
      JOIN memory_entities s ON s.id = r.source_id
      JOIN memory_entities t ON t.user_id = s.user_id AND t.id = r.target_id
    ON CONFLICT (user_id, src_type, src_id, rel, predicate, dst_type, dst_id) DO NOTHING
    RETURNING 1
""")  # noqa: S608 — constants

_MENTION_ROWS = """
    jsonb_to_recordset(CAST(:rows AS jsonb))
        AS r(conversation_id text, entity_id text, channel text, created_at timestamptz)
      JOIN memory_conversations c ON c.id = r.conversation_id
      JOIN memory_entities e ON e.user_id = c.user_id AND e.id = r.entity_id
"""
_INSERT_MENTIONS = text(f"""
    INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel, created_at)
    SELECT c.user_id, 'conversation', c.id, 'MENTIONS', 'entity', e.id, COALESCE(r.channel, e.channel),
           COALESCE(r.created_at, NOW())
      FROM {_MENTION_ROWS}
    ON CONFLICT DO NOTHING
    RETURNING 1
""")  # noqa: S608 — constants
_COUNT_MENTIONS = text(f"""
    SELECT count(*) FROM (SELECT DISTINCT c.id, e.id FROM {_MENTION_ROWS}) AS written (conversation_id, entity_id)
""")  # noqa: S608 — constants


# Extract's wipe. Its transaction sees the store as it was at its first query.
_ONE_MOMENT = text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
# How PostgreSQL ends such a transaction where a later change stands in its way
# (serialization_failure, deadlock_detected), and how often it is tried again: a recall
# that stamps a fact as used is such a change, and is gone the next time.
_OVERTAKEN = frozenset({"40001", "40P01"})
_WIPE_ATTEMPTS = 3

# A place names one row: the transcript has one to each.
_DELETE_TRANSCRIPT = text("""
    WITH gone AS (
        DELETE FROM conversation_logs
         USING unnest(CAST(:conversations AS uuid[]), CAST(:places AS integer[])) AS named(conversation, place)
         WHERE conversation_id = named.conversation AND turn_index = named.place
        RETURNING 1)
    SELECT count(*) FROM gone
""")

Collections = dict[str, list[dict[str, Any]]]


class ChannelsChanged(RuntimeError):
    """The channels were written to while they were being wiped. Nothing was deleted."""


class PortabilityStore:
    """Export, import, and Extract's counting and wiping for one user's memory. See
    the module docstring."""

    # -- export ----------------------------------------------------------

    def read_collections(
        self,
        user_id: str,
        channels: list[str] | None,
        include_global: bool = True,
        vectors: bool = True,
    ) -> Collections:
        """Every record `user_id` holds in `channels` (None = every channel), each as
        the envelope holds it and each family in order of id: the row's columns
        under the envelope's names, a vector as a list of numbers (none without
        `vectors`), the keys that carry a record's links, and no key for an absent
        value. With `include_global`, ``_global`` rides along with the named channels.
        An edge is read when either end is in `channels`, or both ends are in what is
        read. The transcript's rows come last (``pg_conversation_logs``), in order of
        their conversation and place."""
        user = require_user(user_id)
        with user_scope(user) as session:
            return self._read(session, user, _named(channels), include_global=include_global, vectors=vectors)

    @staticmethod
    def _read(
        session: Session, user_id: str, chans: list[str] | None, *, include_global: bool, vectors: bool,
    ) -> Collections:
        """`read_collections`, in a session that is in the user's scope."""
        params: dict[str, Any] = {} if chans is None else {"channels": chans}

        def scope(column: str = "channel") -> str:
            return _scope(column, chans, include_global=include_global)

        def vector(column: str = "embedding") -> str:
            return f"CAST({column} AS text) AS embedding" if vectors else "NULL AS embedding"

        by_id = 'ORDER BY id COLLATE "C"'
        out: Collections = {}
        out["conversations"] = _rows(session, f"""
            SELECT id, channel, agent_id, started_at, consolidated, self_consolidated,
                   NULLIF(archived, FALSE) AS archived,
                   NULLIF(patterns_extracted, FALSE) AS patterns_extracted,
                   outcome_success, outcome_task_type
              FROM memory_conversations WHERE {scope()} {by_id}
        """, params)  # noqa: S608 — the scope is this module's own text; values are bound
        out["turns"] = _rows(session, f"""
            SELECT id, conversation_id, turn_index AS index, timestamp, role, content, token_count,
                   channel, agent_id, agent_name, NULLIF(archived, FALSE) AS archived,
                   CASE WHEN role <> 'assistant' THEN consolidated_at END AS consolidated,
                   CASE WHEN role = 'assistant' THEN consolidated_at END AS self_consolidated,
                   {vector()}
              FROM memory_turns WHERE {scope()} {by_id}
        """, params)  # noqa: S608
        out["entities"] = _rows(session, f"""
            SELECT id, name, type, aliases, description, salience, CAST(properties AS text) AS properties,
                   channel, first_seen, last_accessed, access_count,
                   NULLIF(promoted_from, CAST('{{}}' AS text[])) AS promoted_from, promoted_at,
                   last_promoted, {vector()}
              FROM memory_entities WHERE {scope()} {by_id}
        """, params)  # noqa: S608
        out["facts"] = _rows(session, f"""
            SELECT f.id, f.claim, f.claim_hash, f.confidence, f.source, f.source_turn_id, f.channel,
                   f.created_at, f.last_accessed, f.access_count, f.salience, f.temporal_context,
                   f.superseded_at, f.superseded_by_id, f.supersedes_id, f.flagged_for_review,
                   f.forgotten_at, NULLIF(f.promoted_from, CAST('{{}}' AS text[])) AS promoted_from,
                   f.promoted_at, f.last_promoted, {vector('f.embedding')},
                   {_linked('ABOUT', 'fact', 'entity', 'f')} AS entity_ids,
                   {_linked('DERIVED_FROM', 'fact', 'conversation', 'f')} AS conversation_ids
              FROM memory_facts f WHERE {scope('f.channel')} ORDER BY f.id COLLATE "C"
        """, params)  # noqa: S608
        out["goals"] = _rows(session, f"""
            SELECT id, description, status, priority, parent_goal_id, channel, conversation_id,
                   created_at, deadline, completed_at, result, {vector()}
              FROM memory_goals WHERE {scope()} {by_id}
        """, params)  # noqa: S608
        out["strategies"] = _rows(session, f"""
            SELECT s.id, s.description, s.context_pattern, s.tool_sequence, s.success_count,
                   s.failure_count, s.channel, s.created_at, s.last_used,
                   {vector('s.embedding')},
                   {_linked('SUCCEEDED_IN', 'strategy', 'conversation', 's')} AS succeeded_in,
                   {_linked('FAILED_IN', 'strategy', 'conversation', 's')} AS failed_in
              FROM memory_strategies s WHERE {scope('s.channel')} ORDER BY s.id COLLATE "C"
        """, params)  # noqa: S608
        out["procedures"] = _rows(session, f"""
            SELECT p.id, p.trigger, CAST(p.trigger_features AS text) AS trigger_features, p.body,
                   p.rationale, p.channel, p.channel AS scope, p.agent_id, p.strength, p.evidence_refs,
                   p.signal_kinds, p.created_at, p.last_reinforced, {vector('p.embedding')},
                   {_linked('DISTILLED_FROM', 'procedure', 'conversation', 'p')} AS conversation_ids
              FROM memory_procedures p WHERE {scope('p.channel')} ORDER BY p.id COLLATE "C"
        """, params)  # noqa: S608
        out["tool_invocations"] = _rows(session, f"""
            SELECT conversation_id, turn_index, timestamp, tool_name, tool_input, tool_output,
                   success, latency_ms, error_message, channel
              FROM memory_tool_invocations WHERE {scope()}
             ORDER BY conversation_id COLLATE "C", turn_index, tool_name COLLATE "C", timestamp
        """, params)  # noqa: S608
        edges = _edge_selects(chans, include_global=include_global)
        out["entity_relationships"] = [
            {**row.pop("props", {}), **row}
            for row in _rows(session, edges["entity_relationships"] + """
             ORDER BY e.src_id COLLATE "C", e.dst_id COLLATE "C", e.rel COLLATE "C", e.predicate COLLATE "C"
            """, params)
        ]
        out["entity_mentions"] = _rows(session, edges["entity_mentions"] + """
             ORDER BY e.src_id COLLATE "C", e.dst_id COLLATE "C"
        """, params)
        out["pg_conversation_logs"] = _rows(session, f"""
            SELECT CAST(conversation_id AS text) AS conversation_id, turn_index, timestamp, role, content,
                   content_hash, token_count, model, channel, agent_id, metadata
              FROM conversation_logs WHERE {scope()} AND {THEIRS} AND {_IN_MEMORY}
             ORDER BY conversation_id, turn_index
        """, {**params, "user_id": user_id})  # noqa: S608
        return out

    # -- Extract ---------------------------------------------------------

    def count_channels(self, user_id: str, channels: list[str]) -> dict[str, int]:
        """Per-family counts, of rows, of the two edge families and of the user's
        transcript rows, under the exact channel scope Extract exports and wipes."""
        chans = _named(channels)
        params: dict[str, Any] = {"user_id": user_id} if chans is None else {"user_id": user_id, "channels": chans}
        exact = _scope("channel", chans, include_global=False)
        parts = [
            f"SELECT '{family}' AS family, count(*) AS held FROM {table} WHERE {exact}"  # noqa: S608 — constants
            for family, table in _FAMILY_TABLES
        ]
        parts += [
            f"SELECT '{family}', count(*) FROM ({select}) AS edges"  # noqa: S608 — constants
            for family, select in _edge_selects(chans, include_global=False).items()
        ]
        parts.append(f"""
            SELECT 'pg_conversation_logs', count(*) FROM conversation_logs WHERE {exact} AND {THEIRS} AND {_IN_MEMORY}
        """)  # noqa: S608 — constants
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(text(" UNION ALL ".join(parts)), params).all()
        return {family: int(held) for family, held in rows}

    def count_transcript_rows_outside_memory(self, user_id: str, channels: list[str]) -> int:
        """How many transcript rows of `channels`, the user's or nobody's, are in a
        conversation the user's memory does not hold: no export of theirs holds them, and
        Extract leaves them where they are."""
        outside = text(f"""
            SELECT count(*) FROM conversation_logs
             WHERE {_scope('channel', channels, include_global=False)} AND {THEIRS} AND NOT {_IN_MEMORY}
        """)  # noqa: S608 — the scope is this module's own text; values are bound
        with user_scope(require_user(user_id)) as session:
            return int(session.execute(outside, {"user_id": user_id, "channels": channels}).scalar_one())

    def wipe_channels(
        self, user_id: str, channels: list[str], check: Callable[[Collections], None],
    ) -> dict[str, int]:
        """Extract's wipe: show `check` what `channels` hold, and delete exactly that.

        One transaction reads the channels as an exact export does (`read_collections`,
        without the vectors), hands that to `check`, which raises to refuse it, and deletes
        it, memory and transcript. It sees the store as it is at one moment. So a record
        written to the channels later stays where it is; and where one of these was changed
        since, or one was added that cannot stay without them (a tool call of a conversation
        that goes), PostgreSQL ends the transaction with nothing deleted, and it is tried
        again: `check` then sees the change. Raises `ChannelsChanged` when that does not
        come to rest. Returns how many of each family went."""
        user = require_user(user_id)
        for _ in range(_WIPE_ATTEMPTS):
            try:
                with get_postgres_session() as session:
                    session.execute(_ONE_MOMENT)
                    enter_user_scope(session, user)
                    held = self._read(session, user, _named(channels), include_global=False, vectors=False)
                    check(held)
                    wiped = self._wipe_scope(session, channels)
                    leave_scope(session)
                    rows = held["pg_conversation_logs"]
                    wiped["pg_conversation_logs"] = int(session.execute(_DELETE_TRANSCRIPT, {
                        "conversations": [row["conversation_id"] for row in rows],
                        "places": [row["turn_index"] for row in rows],
                    }).scalar_one())
                    for family, went in wiped.items():
                        shown = len(held[family])
                        # Fewer mentions: a conversation that stays keeps those of entities that stay.
                        if went != shown and not (family == "entity_mentions" and went < shown):
                            raise RuntimeError(f"the wipe would take {went} {family}, and had shown {shown}")
                return wiped
            except DBAPIError as e:
                if getattr(e.orig, "pgcode", None) not in _OVERTAKEN:
                    raise
                logger.info("Extract's wipe was overtaken by another write to its channels")
        raise ChannelsChanged("the channels were written to each time they were to be wiped")

    def wipe_transcript(self, user_id: str | None, channel: str | list[str] | None) -> int:
        """Delete the user's transcript in `channel` (exact match; None or ``_all`` is every
        channel), and say how many turns went. Replace-mode import's: the memory of the
        channels is wiped by `write_collections`."""
        with get_postgres_session() as session:
            return turn_log.remove(session, user_id=user_id, channels=_named(channel))

    def _wipe_scope(self, session: Session, channel: str | list[str] | None) -> dict[str, int]:
        """Delete the scope's rows in `channel` (exact match, no ``_global`` spill;
        None or ``_all`` is every channel) and say how many of each family went, the
        two edge families among them: the edges the deleted rows take with them.

        A row goes by its own channel, a turn and a tool call included, which is how
        the export and the count read them. A conversation of the channel is deleted
        when nothing is left in it. One that still holds a turn or a tool call of another
        channel is not: it leaves the channel for that one's, and is counted, as it is no
        longer here. Its mentions of entities that stay are left to it, and not counted.
        These two are all that an export of the channel has and this does not delete."""
        chans = _named(channel)
        params: dict[str, Any] = {} if chans is None else {"channels": chans}
        exact = _scope("channel", chans, include_global=False)
        wiped: dict[str, int] = {}

        def edges(family: str, going: str = "TRUE") -> int:
            """The family's edges in scope, while both of their ends are there to be asked."""
            _, ends, where = _edges_where(family, chans, include_global=False)
            return _deleted(session, f"memory_edges e USING {ends}", f"{where} AND {going}", params)

        wiped["entity_relationships"] = edges("entity_relationships")
        for family, table in (
            ("facts", "memory_facts"), ("strategies", "memory_strategies"),
            ("goals", "memory_goals"), ("procedures", "memory_procedures"),
            ("turns", "memory_turns"), ("tool_invocations", "memory_tool_invocations"),
        ):
            wiped[family] = _deleted(session, table, exact, params)
        wiped["entity_mentions"] = edges(
            "entity_mentions",
            f"({_scope('other.channel', chans, include_global=False)} OR NOT {_holds_something('one')})",
        )
        wiped["entities"] = _deleted(session, "memory_entities", exact, params)
        here = _scope("c.channel", chans, include_global=False)
        handed_on = int(session.execute(text(f"""
            WITH moved AS (
                UPDATE memory_conversations AS c
                   SET channel = COALESCE(
                           (SELECT t.channel FROM memory_turns t
                             WHERE t.user_id = c.user_id AND t.conversation_id = c.id
                             ORDER BY t.turn_index LIMIT 1),
                           (SELECT i.channel FROM memory_tool_invocations i
                             WHERE i.user_id = c.user_id AND i.conversation_id = c.id
                             ORDER BY i.timestamp, i.id LIMIT 1))
                 WHERE {here} AND {_holds_something('c')}
                RETURNING 1)
            SELECT count(*) FROM moved
        """), params).scalar_one())  # noqa: S608 — the scope is this module's own text; values are bound
        wiped["conversations"] = handed_on + _deleted(session, "memory_conversations AS c", here, params)
        return wiped

    # -- import ----------------------------------------------------------

    def write_collections(
        self,
        user_id: str,
        export: MemoryExport,
        *,
        replace: bool = False,
        channel: str | list[str] | None = None,
    ) -> dict[str, tuple[int, int]]:
        """Write an envelope's rows under `user_id` in one transaction: all of it or,
        on any error, none of it. With `replace`, first deletes the user's rows in
        `channel` (None or "_all" = every channel) in the same transaction. Vectors
        must already be on the rows. Returns per-family (created, total): total is
        the rows of the file that are now in the store, which is fewer than the file
        holds where a row could not be written (said in the log) or an end of an
        edge is not the user's."""
        user = require_user(user_id)
        embedder = embedder_name()
        turns, folded = _placed(export.turns, export.pg_conversation_logs)
        if folded:
            logger.warning(
                "Import left out %d of the file's turns: a place in a conversation holds one turn, and the "
                "file held more than one there, or a turn with no place",
                folded,
            )
        results: dict[str, tuple[int, int]] = {}
        with user_scope(user) as session:
            if replace:
                self._wipe_scope(session, channel)

            def family(name: str, spec: _Family, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
                prepared, left_out = _prepared(spec, rows)
                if left_out:
                    logger.warning("Import left out %d of the file's %s: no id, or no text", left_out, name)
                update, insert = (text(statement) for statement in spec.statements())
                made_by = {"embedder": embedder} if spec.vector else {}
                created = 0
                for batch in _batches(prepared):
                    session.execute(update, {"rows": batch, **made_by})
                    created += len(session.execute(insert, {"rows": batch, "user_id": user, **made_by}).all())
                results[name] = (created, len(prepared))
                return prepared

            def links(spec: tuple[tuple[str, str, str, str], ...], src_type: str, src_table: str,
                      rows: list[dict[str, Any]]) -> None:
                for key, rel, dst_type, dst_table in spec:
                    held = [{"id": row["id"], "ids": _coerced(row.get(key), _LIST)}
                            for row in rows if isinstance(row.get("id"), str) and row.get(key)]
                    statement = text(_LINK.format(
                        src_type=src_type, src_table=src_table, rel=rel, dst_type=dst_type, dst_table=dst_table,
                    ))
                    for batch in _batches(held):
                        session.execute(statement, {"rows": batch})

            family("entities", _ENTITIES, export.entities)
            family("conversations", _CONVERSATIONS, export.conversations)
            placed, _ = _prepared(_TURNS, turns)
            for batch in _batches(placed):
                taken = session.execute(_PLACE_TAKEN, {"rows": batch}).first()
                if taken:
                    raise ValueError(
                        f"the store holds a turn of the file at another place than {taken[1]} of conversation "
                        f"{taken[0]}" if taken[2] else
                        f"the store already holds another turn at place {taken[1]} of conversation {taken[0]}"
                    )
            # A conversation neither the file nor the store has is made for its turns, of the
            # channel of the earliest of them all, not of one statement's.
            earliest: dict[str, dict[str, Any]] = {}
            for turn in sorted(placed, key=lambda turn: turn.get("turn_index") or 0):
                earliest.setdefault(turn["conversation_id"], turn)
            for batch in _batches([
                {"conversation_id": conversation, "channel": turn.get("channel"), "turn_index": turn.get("turn_index")}
                for conversation, turn in earliest.items()
            ]):
                session.execute(_MINT_CONVERSATIONS, {"rows": batch, "user_id": user})
            family("turns", _TURNS, turns)
            # The hash is the claim's own: where a file has none, it is made here, or
            # the fact would never be found as a duplicate of one said again.
            family("facts", _FACTS, [
                {**row, "claim_hash": row.get("claim_hash")
                 or (compute_claim_hash(row["claim"]) if isinstance(row.get("claim"), str) else None)}
                for row in export.facts
            ])
            links(_FACT_LINKS, "fact", "memory_facts", export.facts)
            goals = family("goals", _GOALS, export.goals)
            parents = {row["id"]: row.get("parent_goal_id") for row in export.goals if isinstance(row.get("id"), str)}
            for batch in _batches([{"id": goal["id"], "parent_goal_id": _coerced(parents.get(goal["id"]), _TEXT)}
                                   for goal in goals]):
                session.execute(_SET_PARENTS, {"rows": batch})
            family("strategies", _STRATEGIES, export.strategies)
            links(_STRATEGY_LINKS, "strategy", "memory_strategies", export.strategies)
            family("procedures", _PROCEDURES, [
                {**row, "channel": row.get("channel") or row.get("scope")} for row in export.procedures
            ])
            links(_PROCEDURE_LINKS, "procedure", "memory_procedures", export.procedures)

            calls, left_out = _tool_calls(export)
            if left_out:
                logger.warning("Import left out %d tool call(s): no conversation, tool or time", left_out)
            created = written = 0
            for batch in _batches(calls):
                created += len(session.execute(_INSERT_TOOL_CALLS, {"rows": batch}).all())
                written += int(session.execute(_COUNT_TOOL_CALLS, {"rows": batch}).scalar_one())
            results["tool_invocations"] = (created, written)

            # Edges last: both ends of each are written by now.
            related, left_out = _relationships(export.entity_relationships)
            if left_out:
                logger.warning(
                    "Import left out %d entity relationship(s): no ends, or a kind an import may not write",
                    left_out,
                )
            created = written = 0
            for batch in _batches(related):
                written += session.execute(_UPDATE_RELATIONSHIPS, {"rows": batch}).rowcount  # pyright: ignore[reportAttributeAccessIssue]
                made = len(session.execute(_INSERT_RELATIONSHIPS, {"rows": batch}).all())
                created, written = created + made, written + made
            results["entity_relationships"] = (created, written)

            mentions = list({
                (row.get("conversation_id"), row.get("entity_id")): {
                    "conversation_id": row.get("conversation_id"), "entity_id": row.get("entity_id"),
                    "channel": _coerced(row.get("channel"), _TEXT), "created_at": _coerced(row.get("created_at"), _TS),
                }
                for row in export.entity_mentions
                if isinstance(row.get("conversation_id"), str) and isinstance(row.get("entity_id"), str)
            }.values())
            created = written = 0
            for batch in _batches(mentions):
                created += len(session.execute(_INSERT_MENTIONS, {"rows": batch}).all())
                written += int(session.execute(_COUNT_MENTIONS, {"rows": batch}).scalar_one())
            results["entity_mentions"] = (created, written)
        return results
