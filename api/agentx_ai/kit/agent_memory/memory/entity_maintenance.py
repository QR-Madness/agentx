"""Entity dedupe and merge, inside one transaction the caller commits or rolls back.

The class lives in ``memory/postgres/entity_maintenance.py``; this is the name callers import it by.
"""

from .postgres.entity_maintenance import PgEntityMaintenance as EntityMaintenance

__all__ = ["EntityMaintenance"]
