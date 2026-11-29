"""Goal memory on PostgreSQL: ``memory_goals``.

The twin of ``memory/goal.py``. Same public methods and the same models back;
what it does differently, it does on purpose (Decisions.md ADR-22):

- **A goal says what it is a part of, wherever it is read.** The parent is a
  column here. On the graph only ``get_goal`` reported it; the two listings
  fetched the parent and then dropped it.
- **A parent is one of the user's own goals.** A parent id that names none of
  them is stored as no parent, as on the graph, and a goal whose parent is later
  removed simply stops having one.
- **A deadline is kept.** The graph did not store it.
- **Goals come back without their vector.** It is stored and never searched.
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import text

from ...audit import MemoryType, OperationType
from ...models import Goal
from ..goal import GoalMemory
from ..scope import user_scope
from . import channel_clause, embedder_name, require_user, vector_literal

# A goal as the model has it, without its vector.
_GOAL_COLUMNS = (
    "id, description, status, priority, parent_goal_id, created_at, deadline, channel, conversation_id"
)

_INSERT_GOAL = text("""
    INSERT INTO memory_goals
        (user_id, id, description, status, priority, parent_goal_id, channel, conversation_id,
         deadline, embedding, embedder)
    VALUES
        (:user_id, :id, :description, :status, :priority,
         (SELECT parent.id FROM memory_goals parent WHERE parent.id = :parent_goal_id),
         :channel, :conversation_id, :deadline, CAST(:embedding AS vector), :embedder)
""")

_GOALS_OF_CONVERSATION = text(f"""
    SELECT {_GOAL_COLUMNS} FROM memory_goals
     WHERE conversation_id = :conversation_id
     ORDER BY (status = 'active') DESC, created_at DESC, id
""")  # noqa: S608 — a constant


def _goal(row: Any) -> Goal:
    return Goal(**dict(row))


def _own_channel(channel: str | None) -> tuple[str, dict[str, Any]]:
    """A goal is in reach from its own channel and from ``_global``; with no
    channel named, only ``_global`` is."""
    return channel_clause(channel or "_global")


class PgGoalMemory(GoalMemory):
    """A user's goals, on PostgreSQL. See the module docstring for what differs
    from the graph on purpose."""

    def add_goal(
        self,
        goal: Goal,
        user_id: str,
        channel: str = "_global",
        session_id: str | None = None,
        conversation_id: str | None = None,
    ) -> Goal:
        """Store a new goal for the user, under its parent when that is one of the
        user's goals. The caller supplies ``goal.embedding``."""
        user = require_user(user_id)
        started = time.perf_counter()
        error: str | None = None
        try:
            with user_scope(user) as session:
                session.execute(_INSERT_GOAL, {
                    "user_id": user,
                    "id": goal.id,
                    "description": goal.description,
                    "status": goal.status,
                    "priority": goal.priority,
                    "parent_goal_id": goal.parent_goal_id,
                    "channel": channel,
                    "conversation_id": conversation_id,
                    "deadline": goal.deadline,
                    "embedding": vector_literal(goal.embedding),
                    "embedder": embedder_name() if goal.embedding is not None else None,
                })
            return goal
        except Exception as err:
            error = str(err)
            raise
        finally:
            if self._audit_logger:
                self._audit_logger.log_write(
                    operation=OperationType.STORE.value,
                    memory_type=MemoryType.SEMANTIC.value,
                    user_id=user_id,
                    session_id=session_id,
                    conversation_id=conversation_id,
                    channel=channel,
                    record_ids=[goal.id],
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    success=error is None,
                    error_message=error,
                    metadata={"goal_status": goal.status, "goal_priority": goal.priority},
                )

    def get_goal(self, goal_id: str, user_id: str, channel: str = "_global") -> Goal | None:
        """One of the user's goals, if it is in reach of `channel`."""
        scoped, params = _own_channel(channel)
        query = text(f"SELECT {_GOAL_COLUMNS} FROM memory_goals WHERE id = :goal_id {scoped}")  # noqa: S608 — constants
        with user_scope(require_user(user_id)) as session:
            row = session.execute(
                query, {**params, "goal_id": goal_id if isinstance(goal_id, str) else None},
            ).mappings().first()
        return _goal(row) if row else None

    def complete_goal(
        self,
        goal_id: str,
        user_id: str,
        status: str = "completed",
        result: str | None = None,
        channel: str = "_global",
        session_id: str | None = None,
        conversation_id: str | None = None,
    ) -> bool:
        """Set a goal's status and result and stamp when. True when the user has
        such a goal in reach of `channel`."""
        scoped, params = _own_channel(channel)
        query = text(f"""
            UPDATE memory_goals
               SET status = :status, completed_at = NOW(), result = :result
             WHERE id = :goal_id {scoped}
            RETURNING id
        """)  # noqa: S608 — constants; values are bound
        started = time.perf_counter()
        error: str | None = None
        updated = False
        try:
            with user_scope(require_user(user_id)) as session:
                updated = session.execute(query, {
                    **params,
                    "goal_id": goal_id if isinstance(goal_id, str) else None,
                    "status": status,
                    "result": result,
                }).first() is not None
            return updated
        except Exception as err:
            error = str(err)
            raise
        finally:
            if self._audit_logger:
                self._audit_logger.log_write(
                    operation=OperationType.UPDATE.value,
                    memory_type=MemoryType.SEMANTIC.value,
                    user_id=user_id,
                    session_id=session_id,
                    conversation_id=conversation_id,
                    channel=channel,
                    record_ids=[goal_id] if updated else None,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    success=error is None,
                    error_message=error,
                    metadata={"new_status": status, "goal_found": updated},
                )

    def get_active_goals(self, user_id: str, channel: str = "_global") -> list[Goal]:
        """The user's active goals in reach of `channel`, most urgent first."""
        scoped, params = _own_channel(channel)
        query = text(f"""
            SELECT {_GOAL_COLUMNS} FROM memory_goals
             WHERE status = 'active' {scoped}
             ORDER BY priority DESC, created_at, id
        """)  # noqa: S608 — constants; values are bound
        with user_scope(require_user(user_id)) as session:
            return [_goal(row) for row in session.execute(query, params).mappings()]

    def get_goals_for_conversation(self, conversation_id: str, user_id: str) -> list[Goal]:
        """Every goal the user opened in a conversation, whatever its channel:
        active ones first, then the newest."""
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(_GOALS_OF_CONVERSATION, {"conversation_id": conversation_id}).mappings()
            return [_goal(row) for row in rows]
