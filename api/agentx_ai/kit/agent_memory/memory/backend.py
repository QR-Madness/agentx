"""Where the memory classes are built.

The memory classes are the only door to the memory store, and callers outside
``memory/`` build one through this module instead of constructing it:

    from agentx_ai.kit.agent_memory.memory.backend import episodic_memory
    episodic = episodic_memory(audit_logger=logger)
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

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


def memory_store() -> str:
    """The name of the memory store, as a saved eval run records it."""
    return "postgres"


def episodic_memory(audit_logger: MemoryAuditLogger | None = None) -> EpisodicMemory:
    """Conversations and their turns."""
    return EpisodicMemory(audit_logger=audit_logger)


def semantic_memory(audit_logger: MemoryAuditLogger | None = None) -> SemanticMemory:
    """Entities, facts and what joins them."""
    return SemanticMemory(audit_logger=audit_logger)


def procedural_memory(audit_logger: MemoryAuditLogger | None = None) -> ProceduralMemory:
    """Procedures, strategies and tool use."""
    return ProceduralMemory(audit_logger=audit_logger)


def goal_memory(audit_logger: MemoryAuditLogger | None = None) -> GoalMemory:
    """A user's goals."""
    return GoalMemory(audit_logger=audit_logger)


def consolidation_store() -> AbstractContextManager[ConsolidationStore]:
    """The consolidation sweep's store, opened for one phase of the sweep:
    ``with consolidation_store() as store:``."""
    return ConsolidationStore.open()


def memory_overview() -> MemoryOverview:
    """Counts across the memory types, and the user's profile."""
    return MemoryOverview()


def portability_store() -> PortabilityStore:
    """The store of export, import and Extract: one user's memory, read and written
    in bulk."""
    return PortabilityStore()


def cross_user_store() -> CrossUserStore:
    """The one way into work that spans users."""
    return CrossUserStore()
