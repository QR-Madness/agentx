"""
Shared test utilities, base classes, and helper functions.

This module provides common infrastructure for tests.py and tests_memory.py:
- Skip-condition helpers (Docker, providers, models, embeddings)
- Base test classes (APITestBase, MemoryTestBase, LiveMemoryTestBase, MockRedisTestBase)
- Mock factory functions (Neo4j, PostgreSQL, Redis)
- Shared mock constants (compressor config)
"""

import os
import re
import socket
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

from django.test import Client, TestCase


def named_pgvector_version() -> str:
    """The pgvector version `docker-compose.yml` names for the database image."""
    compose = Path(__file__).resolve().parents[2] / "docker-compose.yml"
    named = re.search(
        r"^\s*image:\s*(?:\$\{AGENTX_POSTGRES_IMAGE:-)?pgvector/pgvector:(\d+\.\d+\.\d+)-pg\d+",
        compose.read_text(encoding="utf-8"), flags=re.M,
    )
    if named is None:
        raise AssertionError(
            "docker-compose.yml does not name the database image by its pgvector version "
            "(pgvector/pgvector:0.8.7-pg16, not a tag that moves)."
        )
    return named.group(1)


# =============================================================================
# Skip-Condition Helpers
# =============================================================================

def _unavailable(what: str) -> bool:
    """Report a missing live dependency: normally a skip (returns False).

    Under ``AGENTX_TEST_REQUIRE_LIVE=1`` (``task test:live``, CI's live job) it
    raises instead, so a green run proves the database-backed tests really ran
    rather than quietly skipping.
    """
    if os.environ.get("AGENTX_TEST_REQUIRE_LIVE") == "1":
        raise RuntimeError(f"AGENTX_TEST_REQUIRE_LIVE=1, but {what}")
    return False


def docker_services_running() -> bool:
    """Check if Docker services (Neo4j, PostgreSQL, Redis) are reachable."""
    services = [("localhost", 7687), ("localhost", 5432), ("localhost", 6379)]
    for host, port in services:
        try:
            with socket.create_connection((host, port), timeout=1):
                pass
        except (TimeoutError, OSError):
            return _unavailable(f"{host}:{port} is not reachable — run `task db:up`")
    return True


def _reachable(port: int) -> bool:
    try:
        with socket.create_connection(("localhost", port), timeout=1):
            pass
    except (TimeoutError, OSError):
        return _unavailable(f"localhost:{port} is not reachable — run `task db:up`")
    return True


def postgres_running() -> bool:
    """Check if PostgreSQL is reachable, for tests that touch no other store."""
    return _reachable(5432)


def neo4j_running() -> bool:
    """Check if Neo4j is reachable, for tests that touch no other store."""
    return _reachable(7687)


# What a throwaway database carries to say it is one: PostgreSQL as the comment
# on the database, the graph as a constraint of this name (on a label nothing
# uses). Neither is removed by deleting what the database holds.
STERILE_MARK = "agentx:sterile-test-store"
STERILE_GRAPH_MARK = "agentx_sterile_test_store"


def sterile_store() -> bool:
    """Whether the run says the databases under test are throwaway ones, so that
    a test may run something that reaches every user or destroys data: a decay of
    every entity, a reset of every mark, a wipe.

    True only when ``AGENTX_TEST_STERILE_STORE=1`` says so. CI's live job sets it
    for its service containers. ``task test:live`` on a developer's own stack does
    not, and those tests skip there, although it requires everything else to run.

    This is the run's word, and half of the gate: it can be left set in a shell,
    or in a file the settings load, after the databases behind the ports have
    changed. A test class gated on it calls `require_sterile_stores` before it
    touches anything, and that asks the databases themselves.
    """
    return os.environ.get("AGENTX_TEST_STERILE_STORE") == "1"


def _postgres_says_sterile() -> bool:
    from sqlalchemy import text

    from agentx_ai.kit.agent_memory.connections import get_postgres_session

    with get_postgres_session() as session:
        comment = session.execute(text(
            "SELECT shobj_description(oid, 'pg_database') FROM pg_database WHERE datname = current_database()"
        )).scalar()
    return comment == STERILE_MARK


def _graph_says_sterile() -> bool:
    from agentx_ai.kit.agent_memory.connections import Neo4jConnection

    with Neo4jConnection.session() as session:
        names = [record["name"] for record in session.run("SHOW CONSTRAINTS YIELD name RETURN name")]
    return STERILE_GRAPH_MARK in names


def require_sterile_stores(*, graph: bool) -> None:
    """Refuse to go on unless each database the tests are about to change says
    itself that it is a throwaway one: PostgreSQL always, the graph when `graph`.

    Call it first in ``setUpClass`` of every class gated on `sterile_store`. A
    database is marked by a deliberate act on that database (Development-Notes,
    "A sterile store"), which CI's live job performs on its service containers.
    """
    unmarked = [
        name for name, wanted, says_so in (
            ("PostgreSQL", True, _postgres_says_sterile),
            ("the graph", graph, _graph_says_sterile),
        ) if wanted and not says_so()
    ]
    if unmarked:
        raise RuntimeError(
            "AGENTX_TEST_STERILE_STORE=1 says the databases under test are throwaway ones, but "
            f"{' and '.join(unmarked)} did not say so. These tests decay, reset and delete what "
            "every user holds, so they will not run. If this is your own stack, unset the flag. "
            "A throwaway database is marked as Development-Notes describes under 'A sterile store'."
        )


def has_configured_provider() -> bool:
    """Check if any model provider is configured."""
    return bool(
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OLLAMA_BASE_URL")
        or os.environ.get("LMSTUDIO_BASE_URL")
    )


def translation_models_available() -> bool:
    """Check the translation models can load without a download.

    Online, an uncached model downloads on first use (slow, but it works — that's
    ``task test``). Offline (``HF_HUB_OFFLINE``/``TRANSFORMERS_OFFLINE``, which
    ``task test:ci`` sets), each model must already be in the local HF cache, so
    the tests that need one skip instead of failing on a fresh CI runner.
    """
    try:
        from huggingface_hub import constants, try_to_load_from_cache

        from agentx_ai.kit.translation import TranslationKit
    except ImportError:
        return False
    if not constants.HF_HUB_OFFLINE:  # also set by TRANSFORMERS_OFFLINE
        return True

    def cached(repo: str, filename: str) -> bool:
        # A str is a cache hit; None / the no-exist sentinel are misses.
        return isinstance(try_to_load_from_cache(repo, filename), str)

    repos = {TranslationKit.language_detection_model_name, TranslationKit.level_ii_translation_model_name}
    return all(
        cached(repo, "config.json")
        and (cached(repo, "model.safetensors") or cached(repo, "pytorch_model.bin"))
        for repo in repos
    )


def embeddings_compatible() -> bool:
    """
    Check if embedding model output dimensions match configured dimensions.

    Loads the embedding provider and compares its actual output dimensions
    against the configured embedding_dimensions setting.
    """
    try:
        from agentx_ai.kit.agent_memory.embeddings import get_embedder
        embedder = get_embedder()
        actual, configured, match = embedder.validate_dimensions()
    except Exception as e:
        return _unavailable(f"the embedding model did not load ({e}) — run `task warmup:embeddings`")
    if not match:
        return _unavailable(f"the embedder outputs {actual} dimensions and the schema expects {configured}")
    return True


# =============================================================================
# Mock Factory Functions
# =============================================================================

def create_mock_neo4j_session() -> MagicMock:
    """Create a mock Neo4j session for testing."""
    mock = MagicMock()
    mock.run.return_value = MagicMock()
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    return mock


def create_mock_postgres_session() -> MagicMock:
    """Create a mock PostgreSQL session for testing."""
    mock = MagicMock()
    mock.execute.return_value = MagicMock()
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    return mock


def create_mock_redis_client() -> MagicMock:
    """Create a mock Redis client for testing."""
    return MagicMock()


# =============================================================================
# Shared Mock Constants
# =============================================================================

COMPRESSOR_CONFIG: dict[str, Any] = {
    "enabled": True,
    "model": "test-model",
    "temperature": 0.2,
    "max_tokens": 1000,
    "max_summary_chars": 2000,
}

COMPRESSOR_CONFIG_DISABLED: dict[str, Any] = {
    **COMPRESSOR_CONFIG,
    "enabled": False,
}


# =============================================================================
# Base Test Classes
# =============================================================================

class APITestBase(TestCase):
    """Base for API endpoint tests with pre-initialized client."""

    def setUp(self) -> None:
        self.client: Client = Client()


class MemoryTestBase(TestCase):
    """Base for memory tests with UUID fixtures."""

    def setUp(self) -> None:
        self.test_user_id: str = str(uuid4())
        self.test_conversation_id: str = str(uuid4())


def forget_test_user(user_id: str, conversation_id: str) -> None:
    """Remove what a live test stored under the user and the conversation it minted.

    ``AgentMemory`` writes in four places: the graph (the user, the conversation and
    what hangs from them), the transcript, the audit log and Redis. A test that mints
    a user and leaves it leaves all four behind, on whatever stores the run reaches.
    CI's are new each run; a developer's own are not. And what is left is not inert:
    the graph's turn search ranks every user's turns and only then keeps the asker's,
    so six leftover turns were enough to push a later test's own turn out of its
    answer.

    Everything that carries either id is deleted, so both must be ids a test minted, and
    an id of any other shape is refused before a store is touched: the user every real
    conversation runs under is called ``default``.
    """
    for name, value in (("user_id", user_id), ("conversation_id", conversation_id)):
        if not _is_minted(value):
            raise ValueError(
                f"forget_test_user deletes everything stored under an id, so it takes only "
                f"an id a test minted with uuid4(): {name}={value!r}"
            )

    from sqlalchemy import text

    from agentx_ai.kit.agent_memory.config import get_settings
    from agentx_ai.kit.agent_memory.connections import (
        Neo4jConnection,
        RedisConnection,
        get_postgres_session,
    )

    with Neo4jConnection.session() as session:
        session.run("MATCH (n) WHERE n.user_id = $u DETACH DELETE n", u=user_id).consume()
        session.run("MATCH (u:User {id: $u}) DETACH DELETE u", u=user_id).consume()
    with get_postgres_session() as session:
        session.execute(
            text("DELETE FROM conversation_logs WHERE conversation_id = :c"), {"c": conversation_id}
        )
        session.execute(text("DELETE FROM memory_audit_log WHERE user_id = :u"), {"u": user_id})
    client = RedisConnection.get_client()
    for stem in ("working", get_settings().retrieval_cache_key_prefix):
        keys = list(client.scan_iter(match=f"{stem}:{user_id}:*"))
        if keys:
            client.delete(*keys)


def _is_minted(value: object) -> bool:
    """Whether the value is what ``str(uuid4())`` gives: the form the test bases mint."""
    if not isinstance(value, str):
        return False
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


def ensure_audit_partitions() -> None:
    """Make sure the audit log can take a row written now.

    The audit log is partitioned by day. The schema makes the first month's partitions
    and a daily job the ones after, so a test store that outlives the month without that
    job running has none for today. A write is then dropped with a warning, and a test
    that reads its audit row back finds nothing. Today's partition is made here if it is
    missing, and tomorrow's for a run that crosses midnight.
    """
    from sqlalchemy import text

    from agentx_ai.kit.agent_memory.connections import get_postgres_session

    with get_postgres_session() as session:
        session.execute(
            text("SELECT create_audit_partition(CURRENT_DATE), create_audit_partition(CURRENT_DATE + 1)")
        )


class LiveMemoryTestBase(MemoryTestBase):
    """Base for memory tests that write to the real stores, and remove what they wrote."""

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(forget_test_user, self.test_user_id, self.test_conversation_id)


class MockRedisTestBase(TestCase):
    """Base for tests needing mocked Redis."""

    def setUp(self) -> None:
        self.mock_redis: MagicMock = MagicMock()
        self.redis_patcher = patch(
            "agentx_ai.kit.agent_memory.connections.RedisConnection.get_client"
        )
        self.mock_get_client: MagicMock = self.redis_patcher.start()
        self.mock_get_client.return_value = self.mock_redis

    def tearDown(self) -> None:
        self.redis_patcher.stop()
