"""Whole-memory bulk reads and writes for one user: export, import and Extract.

The class lives in ``memory/postgres/portability_store.py``; this is the name callers import it by.
"""

from .postgres.portability_store import PgPortabilityStore as PortabilityStore

__all__ = ["PortabilityStore"]
