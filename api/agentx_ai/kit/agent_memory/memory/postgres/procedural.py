"""Procedural memory: ``memory_procedures``, ``memory_strategies``, ``memory_tools``
and ``memory_tool_invocations``.

- **Every call names a user**, the reflex core included.
- **A tool's statistics belong to a user.**
- **A tool call in a conversation's first turn is recorded.** The conversation's
  row is made here if it is missing, which it is until that turn is stored.
- **The call is recorded once**, whole: its input, output, outcome and latency are
  one row of ``memory_tool_invocations``.
- **A strategy's tools are its own list.** There are no links from a strategy to
  the tools' rows, so the statistics read the list.
- **A strategy comes back with its channel**, and rows without their vector.

``stage_candidate``, ``count_candidates`` and ``mark_candidates`` work on the
staging table, ``procedure_candidates``, which is outside the memory scopes.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from ...connections import get_postgres_session
from ...embeddings import get_embedder
from ...models import Procedure, Strategy, storable_json
from ...query_utils import convert_all_datetimes
from ..scope import user_scope
from . import channel_clause, embedder_name, nearest_rows, require_user, similarity, vector_literal

if TYPE_CHECKING:
    from ...audit import MemoryAuditLogger

logger = logging.getLogger(__name__)

# A procedure as recall and the listings read it, and a strategy likewise.
_PROCEDURE_COLUMNS = "id, trigger, body, rationale, channel, agent_id, strength, evidence_refs, signal_kinds"
_STRATEGY_COLUMNS = "id, description, context_pattern, tool_sequence, success_count, failure_count, channel"

# The share of a strategy's runs that worked; an untried one counts as even.
_SUCCESS_RATE = (
    "CASE WHEN ({s}success_count + {s}failure_count) > 0 "
    "THEN {s}success_count * 1.0 / ({s}success_count + {s}failure_count) ELSE 0.5 END"
)


def _append_new(column: str, param: str) -> str:
    """SQL for `column` (a text array) followed by the members of `:param` it does
    not hold yet, each once and in the order given. Both names are constants."""
    return f"""{column} || ARRAY(
               SELECT fresh.item
                 FROM (SELECT DISTINCT ON (given.item) given.item, given.place
                         FROM unnest(CAST(:{param} AS text[])) WITH ORDINALITY AS given(item, place)
                        WHERE given.item IS NOT NULL
                          AND NOT EXISTS (SELECT 1 FROM unnest({column}) AS held(item)
                                           WHERE held.item = given.item)
                        ORDER BY given.item, given.place) AS fresh
                ORDER BY fresh.place)"""  # noqa: S608 — the column and parameter names are the caller's constants


_ENSURE_CONVERSATION = text("""
    INSERT INTO memory_conversations (user_id, id, channel)
    VALUES (:user_id, :conversation_id, :channel)
    ON CONFLICT (user_id, id) DO NOTHING
""")

_RECORD_INVOCATION = text("""
    INSERT INTO memory_tool_invocations
        (user_id, conversation_id, turn_index, tool_name, tool_input, tool_output, success,
         latency_ms, channel)
    VALUES
        (:user_id, :conversation_id, :turn_index, :tool_name, CAST(:tool_input AS jsonb),
         CAST(:tool_output AS jsonb), :success, :latency_ms, :channel)
""")

# A running mean: each call moves the average by its share of the calls so far.
# Every right-hand side reads the row as it was before this call.
_COUNT_TOOL_USE = text("""
    INSERT INTO memory_tools (user_id, name, usage_count, success_count, avg_latency_ms)
    VALUES (:user_id, :tool_name, 1, :succeeded, :latency_ms)
    ON CONFLICT (user_id, name) DO UPDATE
       SET avg_latency_ms = COALESCE(memory_tools.avg_latency_ms, EXCLUDED.avg_latency_ms)
                            + (EXCLUDED.avg_latency_ms
                               - COALESCE(memory_tools.avg_latency_ms, EXCLUDED.avg_latency_ms))
                              / (memory_tools.usage_count + 1),
           usage_count = memory_tools.usage_count + 1,
           success_count = memory_tools.success_count + EXCLUDED.success_count
""")

_INSERT_PROCEDURE = text("""
    INSERT INTO memory_procedures
        (user_id, id, trigger, trigger_features, body, rationale, channel, agent_id, strength,
         evidence_refs, signal_kinds, embedding, embedder)
    VALUES
        (:user_id, :id, :trigger, CAST(:trigger_features AS jsonb), :body, :rationale, :channel,
         :agent_id, 1, CAST(:evidence_refs AS text[]), CAST(:signal_kinds AS text[]),
         CAST(:embedding AS vector), :embedder)
""")

# A procedure or a strategy points at conversations of its own user that exist.
_LINK_CONVERSATIONS = text("""
    INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel)
    SELECT c.user_id, :src_type, :src_id, :rel, 'conversation', c.id, :channel
      FROM memory_conversations c
     WHERE c.id = ANY(CAST(:conversation_ids AS text[]))
    ON CONFLICT DO NOTHING
""")

_REFLEX_PROCEDURES = text("""
    SELECT trigger, body, channel, channel AS scope, strength
      FROM memory_procedures
     WHERE channel = ANY(CAST(:channels AS text[]))
     ORDER BY strength DESC, last_reinforced DESC, id
     LIMIT :limit
""")

_INSERT_STRATEGY = text("""
    INSERT INTO memory_strategies
        (user_id, id, description, context_pattern, tool_sequence, success_count, failure_count,
         channel, last_used, embedding, embedder)
    VALUES
        (:user_id, :id, :description, :context_pattern, CAST(:tool_sequence AS text[]),
         :success_count, :failure_count, :channel, NOW(), CAST(:embedding AS vector), :embedder)
""")


def _texts(values: Any) -> list[str]:
    return [value for value in (values or []) if isinstance(value, str)]


# Cheap, LLM-free detector for an explicit standing rule/preference stated in a
# user message — a high-signal procedural candidate (the "encode" loop). Lossy-
# permissive by design: Slice 1's baseline-deviation filter prunes false positives.
_RULE_TRIGGERS = re.compile(
    r"\b("
    r"from now on|going forward|in (?:the )?future|"
    r"always|never|"
    r"make sure(?: to)?|be sure to|ensure that|"
    r"remember to|don'?t forget to|"
    r"don'?t ever|do not ever|"
    r"i(?:'d| would)? prefer|i prefer|we prefer|we usually|"
    r"please always|please never|you should always|you should never"
    r")\b",
    re.IGNORECASE,
)


def detect_explicit_rule(message: str) -> str | None:
    """Return the rule clause if a message states a standing rule/preference, else None.

    Heuristic only (no LLM): matches imperative/preference phrasing and returns the
    clause from the trigger to the end of its sentence (capped at 500 chars).
    """
    if not message:
        return None
    m = _RULE_TRIGGERS.search(message)
    if not m:
        return None
    # Clause = from the trigger phrase to the next sentence boundary (or end).
    tail = message[m.start():]
    clause = re.split(r"(?<=[.!?\n])\s", tail, maxsplit=1)[0].strip()
    return clause[:500] or None


class PgProceduralMemory:
    """Procedures, strategies and tool use. See the module docstring."""

    def __init__(self, audit_logger: MemoryAuditLogger | None = None):
        """Args:
            audit_logger: Optional audit logger for operation tracking.
        """
        self.embedder = get_embedder()
        self._audit_logger = audit_logger

    # -- staged candidates --------------------------------------------------

    def stage_candidate(
        self,
        conversation_id: str,
        signal: str,
        content: str,
        *,
        context: dict[str, Any] | None = None,
        channel: str = "_global",
        agent_id: str | None = None,
        turn_index: int | None = None,
    ) -> None:
        """Stage a raw procedural-memory candidate (the encode loop).

        A cheap PG insert of a high-signal event — a steer/correction or an
        explicit user rule. Slice 1 consolidation distills `pending` rows into
        scoped Procedures. Mirrors `record_invocation`'s write pattern.
        """
        with get_postgres_session() as session:
            session.execute(
                text(
                    """
                INSERT INTO procedure_candidates
                (conversation_id, turn_index, signal, content, context, channel, agent_id)
                VALUES (:conv_id, :turn_idx, :signal, :content, :context, :channel, :agent_id)
            """
                ),
                {
                    "conv_id": conversation_id,
                    "turn_idx": turn_index,
                    "signal": signal,
                    "content": content,
                    "context": json.dumps(context) if context else None,
                    "channel": channel,
                    "agent_id": agent_id,
                },
            )

    def count_candidates(self, *, status: str = "pending", channel: str | None = None) -> int:
        """Count staged candidates (for observability / stats)."""
        sql = "SELECT COUNT(*) FROM procedure_candidates WHERE status = :status"
        params: dict[str, Any] = {"status": status}
        if channel:
            sql += " AND channel = :channel"
            params["channel"] = channel
        with get_postgres_session() as session:
            return int(session.execute(text(sql), params).scalar() or 0)

    def mark_candidates(
        self,
        candidate_ids: list[int],
        status: str,
        *,
        distilled_into: str | None = None,
    ) -> None:
        """Bulk-update staged candidates' lifecycle (``distilled`` | ``discarded``)."""
        if not candidate_ids:
            return
        with get_postgres_session() as session:
            session.execute(
                text(
                    """
                UPDATE procedure_candidates
                SET status = :status, distilled_into = :distilled_into
                WHERE id = ANY(:ids)
            """
                ),
                {
                    "status": status,
                    "distilled_into": distilled_into,
                    "ids": candidate_ids,
                },
            )

    def _safe_embed(self, text_value: str) -> list[float] | None:
        """Embed text, degrading to None if no embedder is available.

        Keeps procedural writes working (sans vector dedupe/search) on a box
        with no embedding model — consistent with the rest of the kit.
        """
        try:
            return self.embedder.embed_single(text_value)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Procedure embedding skipped (no embedder?): {e}")
            return None

    # -- tool use -----------------------------------------------------------

    def record_invocation(
        self,
        conversation_id: str,
        turn_id: str | None,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_output: Any,
        success: bool,
        latency_ms: int,
        channel: str = "_global",
        turn_index: int | None = None,
        user_id: str | None = None,
    ) -> None:
        """Record one tool call in a conversation of the user's and count it in
        that user's statistics for the tool. `turn_id` is accepted and not stored."""
        user = require_user(user_id)
        # What the call was given and gave back is JSON here, which holds no NUL.
        tool_input, tool_output = storable_json(tool_input), storable_json(tool_output)
        with user_scope(user) as session:
            session.execute(_ENSURE_CONVERSATION, {
                "user_id": user, "conversation_id": conversation_id, "channel": channel,
            })
            session.execute(_RECORD_INVOCATION, {
                "user_id": user,
                "conversation_id": conversation_id,
                "turn_index": turn_index,
                "tool_name": tool_name,
                "tool_input": json.dumps(tool_input, default=str),
                "tool_output": json.dumps(tool_output, default=str) if tool_output else None,
                "success": bool(success),
                "latency_ms": int(latency_ms),
                "channel": channel,
            })
            session.execute(_COUNT_TOOL_USE, {
                "user_id": user,
                "tool_name": tool_name,
                "succeeded": 1 if success else 0,
                "latency_ms": float(latency_ms),
            })

    def get_tool_stats(
        self,
        task_type: str | None = None,
        user_id: str | None = None,
        channel: str | None = None,
    ) -> list[dict[str, Any]]:
        """How the tools in the user's strategies have done, for strategies in
        reach of `channel` and, with `task_type`, those whose context mentions it.
        A tool counts once per strategy that uses it, and only once the user has
        called it. With a task type the rows are ``tool``, ``successes``,
        ``failures``, ``success_rate`` and ``avg_latency``, most successful first;
        without, ``tool``, ``usage_count``, ``success_count``, ``success_rate``
        and ``avg_latency``, most used first."""
        scoped, params = channel_clause(channel, column="s.channel")
        if task_type:
            scoped += " AND strpos(s.context_pattern, :task_type) > 0"
            params["task_type"] = task_type
        totals = text(f"""
            SELECT tool.name AS tool,
                   CAST(sum(s.success_count) AS integer) AS successes,
                   CAST(sum(s.failure_count) AS integer) AS failures,
                   stats.avg_latency_ms AS avg_latency
              FROM memory_strategies s
             CROSS JOIN LATERAL (
                 SELECT DISTINCT used.name FROM unnest(s.tool_sequence) AS used(name)
             ) AS tool
              JOIN memory_tools stats ON stats.user_id = s.user_id AND stats.name = tool.name
             WHERE TRUE {scoped}
             GROUP BY tool.name, stats.avg_latency_ms
        """)  # noqa: S608 — constant fragments; values are bound
        with user_scope(require_user(user_id)) as session:
            tools = [dict(row) for row in session.execute(totals, params).mappings()]
        for tool in tools:
            tried = tool["successes"] + tool["failures"]
            tool["success_rate"] = tool["successes"] / tried if tried else 0.5
        if task_type:
            tools.sort(key=lambda tool: (-tool["success_rate"], tool["tool"]))
            return [
                {key: tool[key] for key in ("tool", "successes", "failures", "success_rate", "avg_latency")}
                for tool in tools
            ]
        tools.sort(key=lambda tool: (-(tool["successes"] + tool["failures"]), tool["tool"]))
        return [
            {
                "tool": tool["tool"],
                "usage_count": tool["successes"] + tool["failures"],
                "success_count": tool["successes"],
                "success_rate": tool["success_rate"],
                "avg_latency": tool["avg_latency"],
            }
            for tool in tools
        ]

    # -- procedures ---------------------------------------------------------

    def learn_procedure(
        self,
        *,
        trigger: str,
        body: str,
        rationale: str = "",
        channel: str = "_global",
        agent_id: str | None = None,
        signal_kinds: list[str] | None = None,
        evidence_refs: list[str] | None = None,
        conversation_ids: list[str] | None = None,
        user_id: str | None = None,
    ) -> Procedure:
        """Store a distilled procedure for the user in `channel`, linked to those
        of `conversation_ids` that are conversations of that user."""
        user = require_user(user_id)
        now = datetime.now(UTC)
        procedure = Procedure(
            trigger=trigger,
            body=body,
            rationale=rationale,
            channel=channel,
            agent_id=agent_id,
            signal_kinds=signal_kinds or [],
            evidence_refs=evidence_refs or [],
            embedding=self._safe_embed(f"{trigger}\n{body}"),
            created_at=now,
            last_reinforced=now,
        )
        with user_scope(user) as session:
            session.execute(_INSERT_PROCEDURE, {
                "user_id": user,
                "id": procedure.id,
                "trigger": procedure.trigger,
                "trigger_features": json.dumps(procedure.trigger_features),
                "body": procedure.body,
                "rationale": procedure.rationale,
                "channel": procedure.channel,
                "agent_id": procedure.agent_id,
                "evidence_refs": _texts(procedure.evidence_refs),
                "signal_kinds": _texts(procedure.signal_kinds),
                "embedding": vector_literal(procedure.embedding),
                "embedder": embedder_name() if procedure.embedding is not None else None,
            })
            if conversation_ids:
                session.execute(_LINK_CONVERSATIONS, {
                    "src_type": "procedure",
                    "src_id": procedure.id,
                    "rel": "DISTILLED_FROM",
                    "channel": procedure.channel,
                    "conversation_ids": _texts(conversation_ids),
                })
        return procedure

    def reinforce_procedure(
        self,
        procedure_id: str,
        *,
        evidence_refs: list[str] | None = None,
        signal_kinds: list[str] | None = None,
        channel: str | None = None,
        user_id: str | None = None,
    ) -> bool:
        """Strengthen one of the user's procedures by one, stamp when, and add the
        evidence and signal kinds it does not hold yet. With a `channel`, only a
        procedure in reach of it. True when there was one."""
        scoped, params = channel_clause(channel, column="p.channel")
        query = text(f"""
            UPDATE memory_procedures AS p
               SET strength = p.strength + 1,
                   last_reinforced = NOW(),
                   evidence_refs = {_append_new('p.evidence_refs', 'evidence_refs')},
                   signal_kinds = {_append_new('p.signal_kinds', 'signal_kinds')}
             WHERE p.id = :procedure_id {scoped}
            RETURNING p.id
        """)  # noqa: S608 — constant fragments; values are bound
        with user_scope(require_user(user_id)) as session:
            found = session.execute(query, {
                **params,
                "procedure_id": procedure_id if isinstance(procedure_id, str) else None,
                "evidence_refs": _texts(evidence_refs),
                "signal_kinds": _texts(signal_kinds),
            }).first()
        return found is not None

    def find_procedures(
        self,
        query: str,
        *,
        channels: list[str] | None = None,
        top_k: int = 5,
        min_score: float | None = None,
        user_id: str | None = None,
    ) -> list[Procedure]:
        """The user's `top_k` procedures whose trigger and body are nearest `query`,
        best first, in `channels` when given and at least `min_score` similar when
        given. Nothing when there is no embedder."""
        user = require_user(user_id)
        embedding = self._safe_embed(query)
        if embedding is None:
            return []
        where, params = "", {}
        if channels:
            where, params = " AND channel = ANY(CAST(:channels AS text[]))", {"channels": list(channels)}
        with user_scope(user) as session:
            rows = nearest_rows(
                session,
                table="memory_procedures",
                columns=_PROCEDURE_COLUMNS,
                where=where,
                params=params,
                embedding=embedding,
                limit=top_k,
            )
        return [
            Procedure(
                id=row["id"],
                trigger=row["trigger"],
                body=row["body"],
                rationale=row["rationale"],
                channel=row["channel"],
                agent_id=row["agent_id"],
                strength=row["strength"],
                evidence_refs=row["evidence_refs"],
                signal_kinds=row["signal_kinds"],
            )
            for row in rows
            if min_score is None or similarity(row["distance"]) >= min_score
        ]

    def get_reflex_procedures(
        self,
        channels: list[str],
        *,
        limit: int = 5,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """The user's strongest procedures in `channels`: the reflex core that
        rides every turn. Each is ``trigger``, ``body``, ``channel`` and
        ``strength``, with ``scope`` repeating the channel for the client that
        still reads it."""
        if not channels:
            return []
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(
                _REFLEX_PROCEDURES, {"channels": list(channels), "limit": max(0, int(limit))},
            ).mappings().all()
        return [dict(row) for row in rows]

    def count_procedures(self, *, channel: str | None = None, user_id: str | None = None) -> int:
        """How many procedures the user has, in reach of `channel` when given."""
        scoped, params = channel_clause(channel)
        query = text(f"SELECT count(*) FROM memory_procedures WHERE TRUE {scoped}")  # noqa: S608 — constants
        with user_scope(require_user(user_id)) as session:
            return int(session.execute(query, params).scalar_one())

    def list_procedures(
        self, user_id: str, channel: str = "_global", offset: int = 0, limit: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        """A page of the user's procedures and how many there are in all,
        strongest first. ``_all`` is every channel, a named channel includes
        ``_global``, and anything else is ``_global`` alone."""
        scoped, params = channel_clause(channel or "_global")
        counted = text(f"SELECT count(*) FROM memory_procedures WHERE TRUE {scoped}")  # noqa: S608 — constants
        page = text(f"""
            SELECT id, trigger, body, rationale, channel AS scope, agent_id, strength, signal_kinds,
                   evidence_refs, channel, last_reinforced
              FROM memory_procedures
             WHERE TRUE {scoped}
             ORDER BY strength DESC, last_reinforced DESC, id
            OFFSET :offset LIMIT :limit
        """)  # noqa: S608 — constants; values are bound
        with user_scope(require_user(user_id)) as session:
            total = session.execute(counted, params).scalar_one()
            rows = session.execute(
                page, {**params, "offset": max(0, int(offset)), "limit": max(0, int(limit))},
            ).mappings().all()
        return [convert_all_datetimes(dict(row)) for row in rows], int(total)

    # -- strategies ---------------------------------------------------------

    def learn_strategy(
        self,
        description: str,
        context_pattern: str,
        tool_sequence: list[str],
        from_conversation_id: str | None = None,
        success: bool = True,
        user_id: str | None = None,
        channel: str = "_global",
    ) -> Strategy:
        """Store a strategy for the user with its first outcome, linked to the
        conversation it worked or failed in when that is one of the user's."""
        user = require_user(user_id)
        strategy = Strategy(
            description=description,
            context_pattern=context_pattern,
            tool_sequence=tool_sequence,
            embedding=self.embedder.embed_single(description),
            success_count=1 if success else 0,
            failure_count=0 if success else 1,
            last_used=datetime.now(UTC),
            channel=channel,
        )
        with user_scope(user) as session:
            session.execute(_INSERT_STRATEGY, {
                "user_id": user,
                "id": strategy.id,
                "description": strategy.description,
                "context_pattern": strategy.context_pattern,
                "tool_sequence": _texts(strategy.tool_sequence),
                "success_count": strategy.success_count,
                "failure_count": strategy.failure_count,
                "channel": channel,
                "embedding": vector_literal(strategy.embedding),
                "embedder": embedder_name() if strategy.embedding is not None else None,
            })
            if isinstance(from_conversation_id, str):
                session.execute(_LINK_CONVERSATIONS, {
                    "src_type": "strategy",
                    "src_id": strategy.id,
                    "rel": "SUCCEEDED_IN" if success else "FAILED_IN",
                    "channel": channel,
                    "conversation_ids": [from_conversation_id],
                })
        return strategy

    def find_strategies(
        self,
        task_description: str,
        top_k: int = 5,
        user_id: str | None = None,
        channel: str | None = None,
    ) -> list[Strategy]:
        """The user's strategies that have worked at least once, for tasks like
        `task_description`: the `2 × top_k` nearest are ranked by how often each
        worked times how near it is, and the best `top_k` returned."""
        user = require_user(user_id)
        embedding = self.embedder.embed_single(task_description)
        scoped, params = channel_clause(channel)
        with user_scope(user) as session:
            rows = nearest_rows(
                session,
                table="memory_strategies",
                columns=_STRATEGY_COLUMNS,
                where=f" AND success_count > 0{scoped}",
                params=params,
                embedding=embedding,
                limit=max(0, int(top_k)) * 2,
            )

        def worth(row: dict[str, Any]) -> float:
            tried = row["success_count"] + row["failure_count"]
            rate = row["success_count"] / tried if tried else 0.5
            return rate * similarity(row["distance"])

        rows.sort(key=worth, reverse=True)
        return [
            Strategy(
                id=row["id"],
                description=row["description"],
                context_pattern=row["context_pattern"],
                tool_sequence=row["tool_sequence"],
                success_count=row["success_count"],
                failure_count=row["failure_count"],
                channel=row["channel"],
            )
            for row in rows[:max(0, int(top_k))]
        ]

    def reinforce_strategy(
        self,
        strategy_id: str,
        success: bool,
        user_id: str | None = None,
        channel: str | None = None,
    ) -> bool:
        """Count one more success or failure for one of the user's strategies and
        stamp when it was used. With a `channel`, only a strategy in reach of it.
        True when there was one."""
        counter = "success_count" if success else "failure_count"
        scoped, params = channel_clause(channel)
        query = text(f"""
            UPDATE memory_strategies
               SET {counter} = {counter} + 1, last_used = NOW()
             WHERE id = :strategy_id {scoped}
            RETURNING id
        """)  # noqa: S608 — the counter is one of two constants; values are bound
        with user_scope(require_user(user_id)) as session:
            found = session.execute(
                query, {**params, "strategy_id": strategy_id if isinstance(strategy_id, str) else None},
            ).first()
        return found is not None

    def list_strategies(
        self, user_id: str, channel: str = "_global", offset: int = 0, limit: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        """A page of the user's strategies and how many there are in all, the ones
        that worked most often first. Channels as in `list_procedures`."""
        scoped, params = channel_clause(channel or "_global")
        counted = text(f"SELECT count(*) FROM memory_strategies WHERE TRUE {scoped}")  # noqa: S608 — constants
        page = text(f"""
            SELECT id, description, tool_sequence, success_count, failure_count,
                   {_SUCCESS_RATE.format(s='')} AS success_rate, channel, last_used
              FROM memory_strategies
             WHERE TRUE {scoped}
             ORDER BY success_count DESC, last_used DESC, id
            OFFSET :offset LIMIT :limit
        """)  # noqa: S608 — constants; values are bound
        with user_scope(require_user(user_id)) as session:
            total = session.execute(counted, params).scalar_one()
            rows = session.execute(
                page, {**params, "offset": max(0, int(offset)), "limit": max(0, int(limit))},
            ).mappings().all()
        strategies = []
        for row in rows:
            strategy = convert_all_datetimes(dict(row))
            strategy["success_rate"] = float(strategy["success_rate"])
            strategies.append(strategy)
        return strategies, int(total)
