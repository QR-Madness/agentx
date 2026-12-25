"""Working memory - fast, ephemeral memory for current session state using Redis."""

from typing import Any, TYPE_CHECKING, cast
import json
import re

from ..connections import RedisConnection
from ..config import get_settings
from .sql import require_user

if TYPE_CHECKING:
    from ..audit import MemoryAuditLogger


class WorkingMemory:
    """
    Fast, ephemeral memory for current session state.
    Uses Redis for sub-millisecond access.
    """

    def __init__(
        self,
        user_id: str,
        conversation_id: str | None = None,
        channel: str = "_global",
        audit_logger: MemoryAuditLogger | None = None
    ):
        """Initialize working memory.

        Args:
            user_id: User ID
            conversation_id: Conversation ID
            channel: Memory channel (default: _global)
            audit_logger: Optional audit logger for operation tracking.
        """
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.channel = channel
        self.redis = RedisConnection.get_client()
        self._audit_logger = audit_logger

        # Key prefixes - include channel for isolation
        self.session_key = f"working:{user_id}:{channel}:{conversation_id or 'global'}"
        self.turns_key = f"{self.session_key}:turns"
        self.context_key = f"{self.session_key}:context"

    @staticmethod
    def forget(user_id: str | None, *, channel: str | None = None, conversation_id: str | None = None) -> int:
        """Delete a user's working memory: in a channel, of a conversation (in every
        channel), or all of it. Returns how many keys went. Refuses a call without a user."""
        def literal(part: str | None) -> str:
            return "*" if part is None else re.sub(r"([*?\[\]\\])", r"\\\1", part)

        client = RedisConnection.get_client()
        # The turns, and one key for each value of the context (see `__init__`).
        pattern = f"working:{literal(require_user(user_id))}:{literal(channel)}:{literal(conversation_id)}:*"
        keys = list(client.scan_iter(match=pattern, count=1000))  # keys looked at in one round trip
        return cast(int, client.delete(*keys)) if keys else 0

    def add_turn(self, turn) -> None:
        """
        Add a turn to working memory (keeps last N turns).

        Args:
            turn: Turn object to add
        """
        turn_data = {
            "id": turn.id,
            "index": turn.index,
            "role": turn.role,
            "content": turn.content,
            "timestamp": turn.timestamp.isoformat()
        }

        # Push to list, trim to max size. The same turn added again removes its
        # identical entry and is put at the front.
        entry = json.dumps(turn_data)
        self.redis.lrem(self.turns_key, 0, entry)
        self.redis.lpush(self.turns_key, entry)
        self.redis.ltrim(self.turns_key, 0, get_settings().max_working_memory_items - 1)

        # Set TTL (1 hour default)
        self.redis.expire(self.turns_key, 3600)

    def get_recent_turns(self, limit: int = 10) -> list[dict[str, Any]]:
        """
        Get most recent turns from working memory.

        Args:
            limit: Maximum number of turns to return (capped to max_working_memory_items)

        Returns:
            List of turn dictionaries
        """
        # Cap limit to configured maximum to prevent resource exhaustion
        effective_limit = min(max(1, limit), get_settings().max_working_memory_items)
        turns = self.redis.lrange(self.turns_key, 0, effective_limit - 1)

        # Refresh TTL on access (sliding window expiry)
        if turns:
            self.redis.expire(self.turns_key, 3600)

        if not isinstance(turns, list):
            return []
        # json.loads() accepts str, bytes, or bytearray - type: ignore for redis ResponseT
        return [json.loads(t) for t in turns]  # type: ignore[arg-type]

    def set(self, key: str, value: Any, ttl_seconds: int = 3600) -> None:
        """
        Set a value in working memory.

        Args:
            key: Key name
            value: Value to store
            ttl_seconds: Time to live in seconds
        """
        full_key = f"{self.context_key}:{key}"
        self.redis.set(full_key, json.dumps(value), ex=ttl_seconds)

    def get(self, key: str) -> Any | None:
        """
        Get a value from working memory.

        Args:
            key: Key name

        Returns:
            Stored value or None
        """
        full_key = f"{self.context_key}:{key}"
        value = self.redis.get(full_key)
        if value and isinstance(value, (str, bytes)):
            return json.loads(value)
        return None

    def delete(self, key: str) -> None:
        """
        Delete a value from working memory.

        Args:
            key: Key name
        """
        full_key = f"{self.context_key}:{key}"
        self.redis.delete(full_key)

    def get_context(self) -> dict[str, Any]:
        """
        Get all working memory context.

        Returns:
            Dictionary of all context values
        """
        # Use SCAN instead of KEYS to avoid blocking Redis (O(N) blocking)
        pattern = f"{self.context_key}:*"
        keys: list[str] = []
        cursor: int = 0
        while True:
            result = cast(tuple, self.redis.scan(cursor, match=pattern, count=100))
            cursor = int(result[0])
            batch = result[1]
            if isinstance(batch, list):
                keys.extend(str(k) for k in batch)
            if cursor == 0:
                break

        context: dict[str, Any] = {}
        for key in keys:
            short_key = key.replace(f"{self.context_key}:", "")
            value = self.redis.get(key)
            if value and isinstance(value, (str, bytes)):
                context[short_key] = json.loads(value)

        # Include recent turns
        context["recent_turns"] = self.get_recent_turns()

        return context

    def clear_session(self) -> None:
        """Clear all working memory for this session."""
        # Use SCAN instead of KEYS to avoid blocking Redis
        pattern = f"{self.session_key}:*"
        cursor: int = 0
        while True:
            result = cast(tuple, self.redis.scan(cursor, match=pattern, count=100))
            cursor = int(result[0])
            keys = result[1]
            if keys and isinstance(keys, list):
                key_strs = [str(k) for k in keys]
                self.redis.delete(*key_strs)
            if cursor == 0:
                break
