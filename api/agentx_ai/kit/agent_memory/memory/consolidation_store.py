"""The consolidation sweep's queries.

The class lives in ``memory/postgres/consolidation_store.py``; this is the name callers import it by.
"""

from .postgres.consolidation_store import PgConsolidationStore as ConsolidationStore, TURN_MARKERS

__all__ = ["ConsolidationStore", "TURN_MARKERS"]
