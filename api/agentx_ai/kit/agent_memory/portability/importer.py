"""Idempotently restore a MemoryExport into the memory store and the transcript.

Every record is written by its stable ``id`` (or, for the id-less tool call, by
a natural key), so re-importing the same envelope is a
no-op. Exports are text-only, so every embedding is recomputed from the node's
canonical text with this instance's model on import (which also makes exports
portable across embedding models).

Modes:
    - ``merge``   — upsert; leaves nodes outside the envelope untouched.
    - ``replace`` — deletes the user's nodes in the target channel(s) first, so
      the channel ends up matching the envelope exactly.

The memory writes are the portability store's (``memory.backend``), on whichever
store the process runs; this module regenerates embeddings, restores the
transcript (and, beside the graph, the tool-call audit table) and reports. A
transcript row is written as the importer's and names the turn the file has at
its place (`turns_by_place`), in a transaction of its own.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import bindparam, text
from typing import Literal

from ..connections import get_postgres_session
from ..embeddings import get_embedder
from ..memory.backend import portability_store
from ..models import storable_json, storable_text
from .schema import SCHEMA_VERSION, MemoryExport

if TYPE_CHECKING:
    from ..memory.portability_store import PortabilityStore

logger = logging.getLogger(__name__)

ImportMode = Literal["merge", "replace"]

# Import re-embeds every node; batch in bounded chunks (queue interleaving +
# remote input caps) with a generous background wait (ingestion precedent).
_IMPORT_EMBED_CHUNK = 128
_IMPORT_EMBED_TIMEOUT_S = 600.0


def mirror_tables(store: PortabilityStore) -> tuple[str, ...]:
    """The tables beside the memory store that an export carries, in the order
    they are wiped: the transcript, and the tool-call audit table where the store
    does not keep a call whole (``PortabilityStore.keeps_tool_calls_whole``)."""
    return ("conversation_logs",) if store.keeps_tool_calls_whole else ("conversation_logs", "tool_invocations")


def wipe_pg_mirror(
    channel: str | list[str] | None,
    tables: tuple[str, ...] = ("conversation_logs", "tool_invocations"),
) -> dict[str, int]:
    """Delete the rows of `tables` in `channel` (exact match): the transcript and,
    beside the graph, the tool-call audit table (see `mirror_tables`).

    The wipe is by channel alone, whatever user a row names, so None / "_all"
    clears every row — mirroring the memory store's wipe-all.
    Returns per-table deleted counts. Shared by replace-mode import and Extract.
    """
    from ..query_utils import SQLFilterBuilder

    chan: str | list[str] | None = None if channel in (None, "_all") else channel
    counts: dict[str, int] = {}
    with get_postgres_session() as session:
        for table in tables:
            builder = SQLFilterBuilder().add_channel_filter(chan, include_global=False)
            where = builder.build()
            result = session.execute(
                text(f"DELETE FROM {table} {where}"), builder.params  # noqa: S608 — fixed table names, bound params
            )
            counts[f"pg_{table}"] = result.rowcount or 0  # pyright: ignore[reportAttributeAccessIssue]
    return counts


# -- The transcript's rows and their turns ---------------------------------

# A transcript row is the file's at its place, with two exceptions: another user's
# row is left as it is, and a turn the importer's own row already names stays
# named. A row of no user becomes the importer's and takes the file's turn, or
# none where the file has none there (a turn is a key only beside its user). A row
# left as it is returns nothing.
_UPSERT_LOG = text("""
    INSERT INTO conversation_logs
    (conversation_id, turn_index, timestamp, role, content, content_hash,
     token_count, model, channel, agent_id, metadata, user_id, turn_id)
    VALUES (CAST(:conversation_id AS UUID), :turn_index, :timestamp, :role,
            :content, :content_hash, :token_count, :model, :channel, :agent_id,
            CAST(:metadata AS JSONB), :user_id, :turn_id)
    ON CONFLICT (conversation_id, turn_index) DO UPDATE
    SET timestamp = EXCLUDED.timestamp,
        role = EXCLUDED.role,
        content = EXCLUDED.content,
        content_hash = EXCLUDED.content_hash,
        token_count = EXCLUDED.token_count,
        model = EXCLUDED.model,
        channel = EXCLUDED.channel,
        agent_id = EXCLUDED.agent_id,
        metadata = EXCLUDED.metadata,
        user_id = EXCLUDED.user_id,
        turn_id = CASE WHEN conversation_logs.user_id IS NULL THEN EXCLUDED.turn_id
                       ELSE COALESCE(conversation_logs.turn_id, EXCLUDED.turn_id) END
    WHERE conversation_logs.user_id IS NULL OR conversation_logs.user_id = EXCLUDED.user_id
    RETURNING 1
""")

# Where the user's transcript already holds each of the given turns.
_HELD_TURNS = text("""
    SELECT conversation_id::text, turn_index, turn_id FROM conversation_logs
    WHERE user_id = :user_id AND turn_id IN :turn_ids
""").bindparams(bindparam("turn_ids", expanding=True))

# What a place's index can be: the column is a 4-byte integer.
_INDEX_LIMIT = 2**31
# What a turn needs to be one the projection holds (as `_placed` of the
# PostgreSQL store has it).
_TURN_NEEDS = ("conversation_id", "role", "content")


def _place(conversation_id: Any, index: Any) -> tuple[str, int] | None:
    """A place in a conversation as the transcript keys it: the conversation's
    UUID in its one spelling, and the index. None where either is not one."""
    if not isinstance(conversation_id, str):
        return None
    if isinstance(index, bool) or not isinstance(index, int) or abs(index) >= _INDEX_LIMIT:
        return None
    try:
        return str(uuid.UUID(conversation_id)), index
    except ValueError:
        return None


def _seconds(value: Any) -> float:
    """A file's timestamp in seconds, 0 where it is not one."""
    if not isinstance(value, str):
        return 0.0
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return 0.0
    return (stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)).timestamp()


def turns_by_place(turns: list[dict[str, Any]], transcript: list[dict[str, Any]]) -> dict[tuple[str, int], str]:
    """The id of the turn that stands at each place of a file, keyed by `_place`.

    One turn to a place and one place to a turn. Of the rows of one id, the later
    stands. Where more than one turn has a place, the one kept is the turn whose
    text is what the file's `transcript` says under that turn's own conversation
    id and index, else the latest, by time and then id. That is the rule of the
    PostgreSQL store (its `_placed`), which keeps one turn to a conversation id as
    the file spells it: the turn named here is always one that store keeps, and
    where a file spells a conversation one way it is the turn the store keeps at
    that place. A turn with no id, conversation, role or text, with a conversation
    id that is not a UUID, or with no index the column takes, has no place."""
    # Keyed as the file spells it, as `_placed` keys it; a turn's own key is a text
    # and a whole number, so only a row with such a key can be met.
    said = {
        (row.get("conversation_id"), row.get("turn_index")): row.get("content")
        for row in transcript
        if isinstance(row.get("conversation_id"), str) and isinstance(row.get("turn_index"), (int, float))
    }

    by_id: dict[str, dict[str, Any]] = {}
    for turn in turns:
        if isinstance(turn.get("id"), str) and all(isinstance(turn.get(key), str) for key in _TURN_NEEDS):
            by_id[turn["id"]] = turn

    def rank(turn: dict[str, Any]) -> tuple[bool, float, str]:
        wanted = said.get((turn["conversation_id"], turn.get("index")))
        return (wanted is not None and turn.get("content") == wanted, _seconds(turn.get("timestamp")), turn["id"])

    standing: dict[tuple[str, int], dict[str, Any]] = {}
    for turn in by_id.values():
        at = _place(turn["conversation_id"], turn.get("index"))
        if at is None:
            continue
        other = standing.get(at)
        if other is None or rank(turn) > rank(other):
            standing[at] = turn
    return {at: turn["id"] for at, turn in standing.items()}


class MemoryImporter:
    """Writes a MemoryExport back into the live stores under one user."""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self._embedder = None
        self._recomputed = 0

    # -- public ----------------------------------------------------------

    def import_export(
        self,
        payload: MemoryExport | dict[str, Any],
        mode: ImportMode = "merge",
        channel: str | list[str] | None = None,
    ) -> dict[str, Any]:
        """Restore `payload`. `channel` overrides the wipe scope for replace mode
        (a list wipes exactly that channel set).

        Returns a summary dict with per-type counts and `recomputed_embeddings`.
        """
        export = self._coerce(payload)
        self._recomputed = 0

        # Exports are text-only: regenerate every embedding from the node's text
        # with THIS instance's model, in Python, before touching the DB (keeps the
        # write transaction short and makes imports portable across embedders).
        self._prepare_embeddings(export)

        wipe_channel: str | list[str] | None = (
            channel if channel is not None else (export.channels or export.channel)
        )
        # One transaction in the memory store: the replace-mode wipe and every family.
        store = portability_store()
        results = store.write_collections(
            self.user_id, export, replace=(mode == "replace"), channel=wipe_channel
        )

        # Replace mode also clears the tables beside the store for the wiped
        # channel(s), so they hold what the store holds.
        pg_wiped = wipe_pg_mirror(wipe_channel, mirror_tables(store)) if mode == "replace" else None

        pg_logs = self._import_pg_logs(export.pg_conversation_logs, export.turns)
        # A store that keeps a tool call whole has already written what the file's
        # audit rows carry, into the call itself; the audit table is not its own.
        pg_tools = 0 if store.keeps_tool_calls_whole else self._import_pg_tools(export.pg_tool_invocations)

        summary = {
            "mode": mode,
            "channel": wipe_channel,
            "recomputed_embeddings": self._recomputed,
            "imported": {
                k: {"created": c, "total": t} for k, (c, t) in results.items()
            },
            "pg_conversation_logs": pg_logs,
            "pg_tool_invocations": pg_tools,
        }
        if pg_wiped is not None:
            summary["pg_wiped"] = pg_wiped
        logger.info("Memory import (user=%s, mode=%s): %s", self.user_id, mode, summary)
        return summary

    # -- embedding handling ---------------------------------------------

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed in bounded chunks. Chunking keeps each queue request small
        enough that live chat embeds interleave between chunks, and under remote
        per-request input caps."""
        if self._embedder is None:
            self._embedder = get_embedder()
        out: list[list[float]] = []
        for start in range(0, len(texts), _IMPORT_EMBED_CHUNK):
            out.extend(self._embedder.embed(
                texts[start:start + _IMPORT_EMBED_CHUNK],
                timeout=_IMPORT_EMBED_TIMEOUT_S,
            ))
        self._recomputed += len(texts)
        return out

    def _prepare_embeddings(self, export: MemoryExport) -> None:
        """Regenerate every node embedding from its canonical text — batched per
        record type (re-embedding is the expensive import step)."""
        groups: list[tuple[list[dict], Callable[[dict], str]]] = [
            (export.turns, lambda t: t.get("content") or ""),
            (export.entities,
             lambda e: f"{e.get('name', '')}: {e.get('description') or e.get('type', '')}"),
            (export.facts, lambda f: f.get("claim") or ""),
            (export.goals, lambda g: g.get("description") or ""),
            (export.strategies, lambda s: s.get("description") or ""),
            # Matches ProceduralMemory.learn_procedure / find_procedures text.
            (export.procedures,
             lambda p: f"{p.get('trigger') or ''}\n{p.get('body') or ''}"),
        ]
        for rows, text_of in groups:
            if not rows:
                continue
            vectors = self._embed_batch([text_of(r) for r in rows])
            for row, vec in zip(rows, vectors, strict=True):
                row["embedding"] = vec



    # -- PostgreSQL ------------------------------------------------------

    @property
    def _owner(self) -> str | None:
        """The user a transcript row is written as: None for an importer with no
        user (the table takes no empty id)."""
        return self.user_id if isinstance(self.user_id, str) and self.user_id.strip() else None

    def _import_pg_logs(self, rows: list[dict[str, Any]], turns: list[dict[str, Any]] | None = None) -> int:
        """Write the file's transcript rows as the importer's, each naming the turn
        that stands at its place in `turns` (`turns_by_place`). Returns how many of
        the file's rows were written.

        A row at a place the transcript already holds is the file's, column for
        column, with two exceptions: a row of another user is left as it is, and a
        turn the importer's own row already names stays named. A turn id the
        importer's transcript holds at another place is not written a second time:
        the row is written without it. An importer with no user writes rows of no
        user, naming no turn (a turn is the key of a user's projection), and only
        where no user's row holds the place."""
        if not rows:
            return 0
        owner = self._owner
        placed = turns_by_place(turns or [], rows) if owner is not None else {}
        # The audit-mirror embedding is left NULL on import — recall uses the
        # recomputed vectors of memory's projection, not this column.
        written = left_alone = elsewhere = 0
        with get_postgres_session() as session:
            held: dict[str, set[tuple[str, int]]] = {}
            if placed:
                for conversation, index, turn_id in session.execute(_HELD_TURNS, {
                    "user_id": owner, "turn_ids": sorted(set(placed.values())),
                }):
                    place = _place(conversation, index)
                    if place is not None:
                        held.setdefault(turn_id, set()).add(place)
            for row in rows:
                place = _place(row.get("conversation_id"), row.get("turn_index"))
                turn_id = placed.get(place) if place is not None else None
                if turn_id is not None and held.get(turn_id, set()) - {place}:
                    turn_id = None
                    elsewhere += 1
                if session.execute(_UPSERT_LOG, self._pg_log_params(row, turn_id)).first() is None:
                    left_alone += 1
                else:
                    written += 1
        if left_alone:
            logger.warning(
                "Import left %d of the file's transcript rows as they were: another user's row holds the place",
                left_alone,
            )
        if elsewhere:
            logger.warning(
                "Import wrote %d of the file's transcript rows without their turn: the transcript holds that "
                "turn at another place",
                elsewhere,
            )
        return written

    def _import_pg_tools(self, rows: list[dict[str, Any]]) -> int:
        # No natural key on tool_invocations → delete the exported conversations'
        # rows, then re-insert. Idempotent across re-imports.
        if not rows:
            return 0
        conv_ids = sorted({r["conversation_id"] for r in rows})
        with get_postgres_session() as session:
            session.execute(
                text("DELETE FROM tool_invocations WHERE conversation_id::text IN :ids")
                .bindparams(bindparam("ids", expanding=True)),
                {"ids": conv_ids},
            )
            for row in rows:
                session.execute(text("""
                    INSERT INTO tool_invocations
                    (conversation_id, turn_index, timestamp, tool_name, tool_input,
                     tool_output, success, latency_ms, error_message, channel)
                    VALUES (CAST(:conversation_id AS UUID), :turn_index, :timestamp, :tool_name,
                            CAST(:tool_input AS JSONB), CAST(:tool_output AS JSONB), :success,
                            :latency_ms, :error_message, :channel)
                """), self._pg_tool_params(row))
        return len(rows)

    # The transcript's rows and the tool calls are written as they were read, without
    # building a turn, so they are made storable here (`models.storable_text`).

    @staticmethod
    def _text_param(value: Any) -> Any:
        return storable_text(value) if isinstance(value, str) else value

    @staticmethod
    def _json_param(value: Any) -> Any:
        import json
        if value is None:
            return None
        if isinstance(value, str):  # JSON text already
            return storable_text(value)
        return json.dumps(storable_json(value))

    def _pg_log_params(self, row: dict[str, Any], turn_id: str | None = None) -> dict[str, Any]:
        return {
            "user_id": self._owner,
            "turn_id": turn_id,
            "conversation_id": row["conversation_id"],
            "turn_index": row["turn_index"],
            "timestamp": row.get("timestamp"),
            "role": row.get("role"),
            "content": self._text_param(row.get("content")),
            "content_hash": row.get("content_hash"),
            "token_count": row.get("token_count"),
            "model": row.get("model"),
            "channel": row.get("channel") or "_global",
            "agent_id": row.get("agent_id"),
            "metadata": self._json_param(row.get("metadata")) or "{}",
        }

    def _pg_tool_params(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "conversation_id": row["conversation_id"],
            "turn_index": row.get("turn_index"),
            "timestamp": row.get("timestamp"),
            "tool_name": row.get("tool_name"),
            "tool_input": self._json_param(row.get("tool_input")) or "{}",
            "tool_output": self._json_param(row.get("tool_output")),
            "success": row.get("success"),
            "latency_ms": row.get("latency_ms"),
            "error_message": self._text_param(row.get("error_message")),
            "channel": row.get("channel") or "_global",
        }

    # -- validation ------------------------------------------------------

    @staticmethod
    def _coerce(payload: MemoryExport | dict[str, Any]) -> MemoryExport:
        export = payload if isinstance(payload, MemoryExport) else MemoryExport.model_validate(payload)
        if export.schema_version > SCHEMA_VERSION:
            raise ValueError(
                f"Export schema_version {export.schema_version} is newer than this "
                f"build supports ({SCHEMA_VERSION}). Upgrade AgentX to import it."
            )
        return export
