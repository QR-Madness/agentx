"""One user's memory at a glance: counts, and the user's profile.

The class lives in ``memory/postgres/overview.py``; this is the name callers import it by.
"""

from .postgres.overview import PgMemoryOverview as MemoryOverview

__all__ = ["MemoryOverview"]
