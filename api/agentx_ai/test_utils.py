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
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import skipIf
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


def _process_store() -> str:
    from agentx_ai.kit.agent_memory.memory.backend import memory_store

    return memory_store()


# Decided once, when the test modules are imported, by the function the memory
# classes are chosen by. Tests that clear its cache and pin another store do not
# move it.
_RUNS_ON_POSTGRES = _process_store() == "postgres"
GRAPH_STORE_ONLY = (
    "exercises the graph store itself (Neo4j classes, sessions or Cypher), and this "
    "process runs on PostgreSQL (MEMORY_STORE=postgres); the run on the graph covers it"
)


def runs_on_postgres() -> bool:
    """Whether this process runs on the PostgreSQL memory store, as decided at import."""
    return _RUNS_ON_POSTGRES


def memory_class_path(graph: str, twin: str) -> str:
    """The dotted path of the memory class ``backend`` builds in this process: the graph
    class (`graph`, under ``memory/``), or its PostgreSQL twin (`twin`, under
    ``memory/postgres/``). For a test that patches the store its subject asks for, so
    that it pins the same glue on either store."""
    package = "agentx_ai.kit.agent_memory.memory"
    return f"{package}.postgres.{twin}" if _RUNS_ON_POSTGRES else f"{package}.{graph}"


def graph_store_only[T: Callable[..., Any]](test_item: T) -> T:
    """Skip a test class or method when the process runs on PostgreSQL.

    For tests that hold only on the graph store:

    - a ``*Neo4jContractTest`` class;
    - a test that mocks ``Neo4jConnection.session`` and asserts on Cypher or on the
      calls the mock received;
    - a test that isolates itself by mocking ``Neo4jConnection.session`` while its
      subject asks ``memory.backend`` for a store: on PostgreSQL that subject gets the
      twin and would read and write real rows, which the tripwire below refuses;
    - a test that patches a graph memory class in place of the store its subject asks
      the backend for (or patch the class ``memory_class_path`` names instead);
    - a test that seeds or reads the graph directly, or pins what the graph answers.

    CI runs the suite once on each store, so such a test still runs, on the graph. A
    test that builds a graph class itself on a mocked session reaches no twin and runs
    on both, harmlessly; it needs no mark.

    Never for a test whose subject should behave the same on both stores and does
    not: that is a defect of the twin or of its caller, and a skip would hide it.
    Prefer marking the methods that need it to marking the whole class.
    """
    return skipIf(_RUNS_ON_POSTGRES, GRAPH_STORE_ONLY)(test_item)


class GraphMockReachedPostgresStore(BaseException):
    """A test mocked the graph session, and its subject then reached the PostgreSQL
    memory store.

    A ``BaseException``, not an ``Exception``, on purpose: the consolidation jobs and
    many store callers catch ``Exception`` and return a result, which would swallow an
    ordinary error and let the test pass after a real write. unittest still reports
    it, as an error of that test, and goes on with the run.
    """


# What `memory/scope.py` opened its sessions with before the tripwire wrapped it
# (None on the graph). Read at call time, so a test of the tripwire can replace it.
_unguarded_postgres_session: Callable[[], Any] | None = None


def _first_store_frame() -> str:
    """Where in the memory store the attempt came from, for the message."""
    import traceback

    for frame in reversed(traceback.extract_stack()):
        if "/memory/postgres/" in frame.filename.replace(os.sep, "/"):
            return f"{frame.filename.rsplit('agentx_ai', 1)[-1]}:{frame.lineno} ({frame.name})"
    return "outside memory/postgres/"


def _install_postgres_tripwire() -> None:
    """Keep a test that mocked the graph session off the PostgreSQL memory store.

    On the graph such a test is isolated: its subject asks ``backend`` for a store,
    gets a graph class, and that class talks to the mock. On PostgreSQL the same
    subject gets a twin, and the twin would read and write real rows (a decay of
    every user's memory, a promotion, a sweep). Every access to memory rows goes
    through ``user_scope`` or ``system_scope``, and both open their session with
    ``get_postgres_session`` as ``scope`` looks it up at call time; that name is
    wrapped, so the check runs before any statement. Installed only when this
    process runs on PostgreSQL: the graph run is untouched.
    """
    global _unguarded_postgres_session
    from unittest.mock import NonCallableMock

    from agentx_ai.kit.agent_memory.connections import Neo4jConnection
    from agentx_ai.kit.agent_memory.memory import scope

    def guarded_postgres_session() -> Any:
        if isinstance(Neo4jConnection.session, NonCallableMock):
            raise GraphMockReachedPostgresStore(
                "this test mocks Neo4jConnection.session, and its subject reached the "
                f"PostgreSQL memory store (from {_first_store_frame()}). Mark the test "
                "test_utils.graph_store_only, or mock the store its subject asks "
                "memory.backend for."
            )
        assert _unguarded_postgres_session is not None
        return _unguarded_postgres_session()

    _unguarded_postgres_session = scope.get_postgres_session
    scope.get_postgres_session = guarded_postgres_session


if _RUNS_ON_POSTGRES:
    _install_postgres_tripwire()


def has_configured_provider() -> bool:
    """Check if any model provider is configured."""
    return bool(
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OLLAMA_BASE_URL")
        or os.environ.get("LMSTUDIO_BASE_URL")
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


def forget_memory_rows(user_id: str) -> None:
    """Delete every PostgreSQL memory row of `user_id`. The user's scope sees that
    user's rows and no one else's (row-level security), so nothing else is touched."""
    from sqlalchemy import text

    from agentx_ai.kit.agent_memory.memory.scope import MEMORY_TABLES, user_scope

    with user_scope(user_id) as session:
        for table in reversed(MEMORY_TABLES):
            session.execute(text(f"DELETE FROM {table}"))  # noqa: S608 — names from MEMORY_TABLES


def forget_test_user(user_id: str, conversation_id: str) -> None:
    """Remove what a live test stored under the user and the conversation it minted.

    ``AgentMemory`` writes in four places: the memory store (the graph, or the
    PostgreSQL memory tables when the process runs on them), the transcript, the audit
    log and Redis. A test that mints a user and leaves it leaves all four behind, on
    whatever stores the run reaches. Both memory stores are cleared, whichever this
    process runs on, since a test may write through a class of either.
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
    forget_memory_rows(user_id)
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
