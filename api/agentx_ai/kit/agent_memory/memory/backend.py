"""Which store the memory classes run on (Decisions.md ADR-21, Slice 3).

The memory classes are the only door to the memory store. While the store moves
from Neo4j to PostgreSQL each class has a twin in ``memory/postgres/`` with the
same public methods, and callers build a class through this module instead of
naming one, so the choice is made in one place:

    from agentx_ai.kit.agent_memory.memory.backend import episodic_memory
    episodic = episodic_memory(audit_logger=logger)

``MEMORY_STORE`` picks the store and is read once per process. It is a
development seam, not a supported setting (ADR-22). Every class has its twin, so
``postgres`` can be selected; it would be refused again for a class added without
one (``TWINS_MISSING``), because a half-moved store would keep turns in one
database and the facts drawn from them in another. The contract tests run each
class's behaviour against both stores.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from functools import cache
from typing import TYPE_CHECKING

from ..config import get_settings
from .consolidation_store import ConsolidationStore
from .cross_user import CrossUserStore
from .episodic import EpisodicMemory
from .goal import GoalMemory
from .overview import MemoryOverview
from .portability_store import PortabilityStore
from .procedural import ProceduralMemory
from .semantic import SemanticMemory

if TYPE_CHECKING:
    from ..audit import MemoryAuditLogger

NEO4J = "neo4j"
POSTGRES = "postgres"

# The memory classes that have no PostgreSQL twin: none. The store can be selected
# while this is empty. A test holds the list to the twins that exist, so a class
# added without one is named here, and `postgres` is refused until it has one.
TWINS_MISSING: tuple[str, ...] = ()


@cache
def memory_store() -> str:
    """The store this process runs on: ``neo4j`` or ``postgres``. Boot-frozen: the
    first read stands until the process ends, whatever the settings do later."""
    value = (get_settings().memory_store or NEO4J).strip().lower()
    if value not in (NEO4J, POSTGRES):
        raise ValueError(f"MEMORY_STORE must be '{NEO4J}' or '{POSTGRES}', not {value!r}")
    if value == POSTGRES and TWINS_MISSING:
        raise RuntimeError(
            "MEMORY_STORE=postgres cannot be used yet: these memory classes have no "
            f"PostgreSQL twin: {', '.join(TWINS_MISSING)} (ADR-21, Slice 3)."
        )
    return value


def episodic_memory(audit_logger: MemoryAuditLogger | None = None) -> EpisodicMemory:
    """The episodic memory class for this process's store."""
    if memory_store() == POSTGRES:
        from .postgres.episodic import PgEpisodicMemory

        return PgEpisodicMemory(audit_logger=audit_logger)
    return EpisodicMemory(audit_logger=audit_logger)


def semantic_memory(audit_logger: MemoryAuditLogger | None = None) -> SemanticMemory:
    """The semantic memory class for this process's store."""
    if memory_store() == POSTGRES:
        from .postgres.semantic import PgSemanticMemory

        return PgSemanticMemory(audit_logger=audit_logger)
    return SemanticMemory(audit_logger=audit_logger)


def procedural_memory(audit_logger: MemoryAuditLogger | None = None) -> ProceduralMemory:
    """The procedural memory class for this process's store."""
    if memory_store() == POSTGRES:
        from .postgres.procedural import PgProceduralMemory

        return PgProceduralMemory(audit_logger=audit_logger)
    return ProceduralMemory(audit_logger=audit_logger)


def goal_memory(audit_logger: MemoryAuditLogger | None = None) -> GoalMemory:
    """The goal memory class for this process's store."""
    if memory_store() == POSTGRES:
        from .postgres.goal import PgGoalMemory

        return PgGoalMemory(audit_logger=audit_logger)
    return GoalMemory(audit_logger=audit_logger)


def consolidation_store() -> AbstractContextManager[ConsolidationStore]:
    """The consolidation sweep's store for this process's store, opened for one
    phase of the sweep: ``with consolidation_store() as store:``."""
    if memory_store() == POSTGRES:
        from .postgres.consolidation_store import PgConsolidationStore

        return PgConsolidationStore.open()
    return ConsolidationStore.open()


def memory_overview() -> MemoryOverview:
    """The memory overview class for this process's store."""
    if memory_store() == POSTGRES:
        from .postgres.overview import PgMemoryOverview

        return PgMemoryOverview()
    return MemoryOverview()


def portability_store() -> PortabilityStore:
    """The store of export, import and Extract for this process's store: one
    user's memory, read and written in bulk."""
    if memory_store() == POSTGRES:
        from .postgres.portability_store import PgPortabilityStore

        return PgPortabilityStore()
    return PortabilityStore()


def cross_user_store() -> CrossUserStore:
    """The cross-user store for this process's store: the one way into work that
    spans users."""
    if memory_store() == POSTGRES:
        from .postgres.cross_user import PgCrossUserStore

        return PgCrossUserStore()
    return CrossUserStore()
