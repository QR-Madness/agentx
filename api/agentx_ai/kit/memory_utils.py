"""
AgentX Agent Memory - memory objects built for the scope a caller names.

Each call to :func:`get_agent_memory` constructs a new ``AgentMemory`` for the
user, conversation, channel and agent it is given. Construction opens no
database connection: the connections and the embedder are process-wide and
lazy, so the memory system costs nothing at startup when the database
services are not running.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import logging
import threading

if TYPE_CHECKING:
    from .agent_memory.memory.interface import AgentMemory

logger = logging.getLogger(__name__)

# Text of the construction failure last logged at ERROR. While calls keep
# failing with the same text they are logged at DEBUG, so a persistent outage
# does not flood the log; a call that builds a memory clears it.
_last_error_text: str | None = None

# Timeout for health checks in seconds
HEALTH_CHECK_TIMEOUT = 5


def get_agent_memory(user_id: str = "default", conversation_id: str | None = None, channel: str = "_default", agent_id: str | None = None) -> AgentMemory | None:
    """
    Build an AgentMemory for the given scope.

    Every call returns a new object carrying exactly the ``user_id``,
    ``conversation_id``, ``channel`` and ``agent_id`` it was given; the module
    keeps no instance. When construction raises, the call logs the failure
    (at ERROR the first time, at DEBUG while later calls fail the same way) and
    returns None, and the next call tries again.

    Args:
        user_id: User identifier for memory isolation
        conversation_id: Optional conversation context
        channel: Memory channel for scoping (default "_default")
        agent_id: Optional agent identifier for self-memory channel

    Returns:
        AgentMemory instance or None if construction fails
    """
    global _last_error_text

    try:
        from .agent_memory.memory.interface import AgentMemory
        memory = AgentMemory(user_id=user_id, conversation_id=conversation_id, channel=channel, agent_id=agent_id)
    except Exception as e:
        text = f"{type(e).__name__}: {e}"
        if text != _last_error_text:
            _last_error_text = text
            logger.error(f"Failed to initialize agent memory: {text}")
        else:
            logger.debug(f"Failed to initialize agent memory (repeated): {text}")
        return None
    _last_error_text = None
    return memory


def check_memory_health() -> dict:
    """
    Check health of memory system connections with timeouts.

    Probes run in parallel daemon threads (bounded by HEALTH_CHECK_TIMEOUT) and
    delegate to each connection manager's `health_check()` — the single source
    of truth for per-store liveness.

    Returns:
        Dict with status of each connection (neo4j, postgres, redis)
    """
    import queue
    from .agent_memory.connections import (
        Neo4jConnection, PostgresConnection, RedisConnection,
    )

    health = {
        "neo4j": {"status": "unknown", "error": None},
        "postgres": {"status": "unknown", "error": None},
        "redis": {"status": "unknown", "error": None},
    }

    results = queue.Queue()

    # name -> connection manager whose health_check() to call
    probes = {
        "neo4j": Neo4jConnection,
        "postgres": PostgresConnection,
        "redis": RedisConnection,
    }

    def _probe(name, manager):
        result = manager.health_check()
        results.put((name, result["status"], result["error"]))

    # Start daemon threads for each check
    threads = []
    for name, manager in probes.items():
        t = threading.Thread(target=_probe, args=(name, manager), daemon=True)
        t.start()
        threads.append(t)
    
    # Wait for all threads to complete or timeout
    for t in threads:
        t.join(timeout=HEALTH_CHECK_TIMEOUT)
    
    # Collect results that completed
    completed = set()
    while not results.empty():
        name, status, error = results.get_nowait()
        health[name]["status"] = status
        health[name]["error"] = error
        completed.add(name)
    
    # Mark any that didn't complete as timed out
    for name in ["neo4j", "postgres", "redis"]:
        if name not in completed:
            health[name]["status"] = "unhealthy"
            health[name]["error"] = f"Connection timed out after {HEALTH_CHECK_TIMEOUT}s"
    
    return health