"""
Redis-backed plan execution state store.

Tracks active plan progress using Redis Hashes with automatic TTL expiration.
State tracking is best-effort — execution continues even if Redis is unavailable.
"""

import logging
from datetime import datetime, UTC
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from redis.typing import EncodableT, FieldT

logger = logging.getLogger(__name__)

PLAN_KEY_PREFIX = "plan"
PLAN_TTL_SECONDS = 3600  # 1 hour, matching working memory

# Subtask statuses that count as terminal — a subtask in any of these has its
# outcome (for good or ill). "running" is not one of them: a process that died
# in the middle of a subtask leaves it so, and that subtask is still to do.
_TERMINAL_STATUSES = {"complete", "failed", "skipped", "abandoned"}

# Plan statuses from which a plan can be resumed: "active" (in-flight) and
# "interrupted" (hard-stopped — Stop/GeneratorExit — with non-terminal work left).
_RESUMABLE_STATUSES = {"active", "interrupted"}


def _get_redis_client():
    """Get Redis client from memory connections (lazy import)."""
    from ..kit.agent_memory.connections import RedisConnection
    return RedisConnection.get_client()


class PlanStateStore:
    """
    Redis-backed storage for active plan execution state.

    Each plan is stored as a Redis Hash with fields for overall status
    and per-subtask status/results. Key pattern: plan:{session_id}:{plan_id}
    """

    def __init__(self, session_id: str):
        self.session_id = session_id

    def _key(self, plan_id: str) -> str:
        return f"{PLAN_KEY_PREFIX}:{self.session_id}:{plan_id}"

    def create(self, plan_id: str, plan) -> None:
        """Initialize plan state in Redis."""
        try:
            client = _get_redis_client()
            key = self._key(plan_id)
            now = datetime.now(UTC).isoformat()

            fields: dict[FieldT, EncodableT] = {
                "status": "active",
                "task": plan.task[:500],
                "complexity": plan.complexity.value,
                "subtask_count": str(len(plan.steps)),
                "completed_count": "0",
                "created_at": now,
                "updated_at": now,
            }

            for step in plan.steps:
                fields[f"subtask:{step.id}:status"] = "pending"
                fields[f"subtask:{step.id}:description"] = step.description[:500]

            client.hset(key, mapping=fields)
            client.expire(key, PLAN_TTL_SECONDS)
            logger.debug(f"Created plan state: {key} ({len(plan.steps)} subtasks)")
        except Exception as e:
            logger.warning(f"Failed to create plan state in Redis: {e}")

    def update_subtask(
        self,
        plan_id: str,
        subtask_id: int,
        status: str,
        result: str | None = None,
        error: str | None = None,
    ) -> None:
        """Atomically update a subtask's status and optional result/error."""
        try:
            client = _get_redis_client()
            key = self._key(plan_id)
            now = datetime.now(UTC).isoformat()

            fields: dict[FieldT, EncodableT] = {
                f"subtask:{subtask_id}:status": status,
                "updated_at": now,
            }
            if result is not None:
                fields[f"subtask:{subtask_id}:result"] = result[:2000]
            if error is not None:
                fields[f"subtask:{subtask_id}:error"] = error[:1000]

            client.hset(key, mapping=fields)

            if status == "complete":
                client.hincrby(key, "completed_count", 1)
            logger.info("plan=%s subtask=%s status=%s", plan_id, subtask_id, status)
        except Exception as e:
            logger.warning(f"Failed to update subtask {subtask_id} state: {e}")

    def get_status(self, plan_id: str) -> dict | None:
        """Read full plan state."""
        try:
            client = _get_redis_client()
            data = cast(dict | None, client.hgetall(self._key(plan_id)))
            return data if data else None
        except Exception as e:
            logger.warning(f"Failed to read plan state: {e}")
            return None

    def is_resumable(self, plan_id: str) -> bool:
        """True when the plan has work left: it is active or interrupted, and one of its
        subtasks has no outcome yet."""
        data = self.get_status(plan_id) or {}
        return data.get("status") in _RESUMABLE_STATUSES and any(
            name.startswith("subtask:") and name.endswith(":status") and value not in _TERMINAL_STATUSES
            for name, value in data.items()
        )

    def get_ttl(self, plan_id: str) -> int | None:
        """Remaining time-to-live (seconds) for the plan's Redis key.

        Returns the seconds until the snapshot expires (how long it stays
        resumable), or ``None`` when the key is missing or has no expiry.
        """
        try:
            client = _get_redis_client()
            ttl = cast(int, client.ttl(self._key(plan_id)))
            return int(ttl) if ttl is not None and ttl >= 0 else None
        except Exception as e:
            logger.warning(f"Failed to read TTL for plan {plan_id}: {e}")
            return None

    def mark_complete(self, plan_id: str, status: str = "complete") -> None:
        """Mark the plan's terminal/transition status (complete|failed|cancelled|interrupted)."""
        try:
            client = _get_redis_client()
            key = self._key(plan_id)
            now = datetime.now(UTC).isoformat()
            client.hset(key, mapping={"status": status, "updated_at": now})
            logger.info("plan=%s status=%s", plan_id, status)
        except Exception as e:
            logger.warning(f"Failed to mark plan {status}: {e}")

    def mark_interrupted(self, plan_id: str) -> None:
        """Mark a plan as hard-stopped with work left — resumable (see _RESUMABLE_STATUSES)."""
        self.mark_complete(plan_id, status="interrupted")

    def clear_cancel(self, plan_id: str) -> None:
        """Best-effort clear the cancel flag (call only AFTER it's been observed,
        so a still-running executor can't miss the cancel request)."""
        try:
            client = _get_redis_client()
            client.hdel(self._key(plan_id), "cancel_requested")
        except Exception as e:
            logger.warning(f"Failed to clear cancel flag for plan {plan_id}: {e}")

    def request_cancel(self, plan_id: str) -> bool:
        """Flag a plan for cancellation. Returns True if the flag was written."""
        try:
            client = _get_redis_client()
            key = self._key(plan_id)
            if not client.exists(key):
                return False
            client.hset(key, "cancel_requested", "1")
            client.expire(key, PLAN_TTL_SECONDS)
            logger.info("plan=%s CANCEL requested", plan_id)
            return True
        except Exception as e:
            logger.warning(f"Failed to request cancel for plan {plan_id}: {e}")
            return False

    def is_cancel_requested(self, plan_id: str) -> bool:
        """Check whether cancellation has been requested for this plan."""
        try:
            client = _get_redis_client()
            value = client.hget(self._key(plan_id), "cancel_requested")
            if value is None:
                return False
            if isinstance(value, bytes):
                value = value.decode()
            return value == "1"
        except Exception as e:
            logger.warning(f"Failed to read cancel flag for plan {plan_id}: {e}")
            return False
