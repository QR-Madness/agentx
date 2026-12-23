"""One user's memory at a glance, on PostgreSQL.

The twin of ``memory/overview.py``. Same public methods and the same shapes back;
what it does differently, it does on purpose (Decisions.md ADR-22):

- **The counts are one query**, in the user's row-level-security scope. The graph
  asked nine.
- **The user's profile costs no query.** Nothing writes a user's preferences,
  expertise or interests, and the tables have no home for them, so the twin
  answers with the user and three empty lists. The graph read them on every
  recall and always found none; it answered with nothing at all for a user it had
  not met.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text

from ..overview import MemoryOverview
from ..scope import user_scope
from . import require_user

# The families the stats view totals, and the ones it breaks down by channel.
_TOTALLED = ("entities", "facts", "strategies", "procedures", "turns")
_BY_CHANNEL = ("entities", "facts", "strategies", "turns")

_COUNTS = text("""
    SELECT 'entities' AS family, channel, count(*) AS held FROM memory_entities GROUP BY channel
    UNION ALL
    SELECT 'facts', channel, count(*) FROM memory_facts GROUP BY channel
    UNION ALL
    SELECT 'strategies', channel, count(*) FROM memory_strategies GROUP BY channel
    UNION ALL
    SELECT 'procedures', channel, count(*) FROM memory_procedures GROUP BY channel
    UNION ALL
    SELECT 'turns', channel, count(*) FROM memory_turns GROUP BY channel
""")


class PgMemoryOverview(MemoryOverview):
    """Totals and per-channel counts for one user's memory, and the user's
    profile, on PostgreSQL. See the module docstring for what differs from the
    graph on purpose."""

    def counts(self, user_id: str) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
        """``(totals, by_channel)``. Totals cover entities, facts, strategies,
        procedures and turns; the breakdown covers entities, facts, strategies and
        turns, keyed by channel."""
        totals: dict[str, int] = dict.fromkeys(_TOTALLED, 0)
        by_channel: dict[str, dict[str, int]] = {}
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(_COUNTS).all()
        for family, channel, held in rows:
            totals[family] += int(held)
            if family in _BY_CHANNEL:
                breakdown: dict[str, int] = by_channel.setdefault(channel, dict.fromkeys(_BY_CHANNEL, 0))
                breakdown[family] = int(held)
        return totals, by_channel

    def user_context(self, user_id: str, channel: str | None = None) -> dict[str, Any]:
        """The user's profile: the user, and no preferences, expertise or
        interests, because nothing stores any. Asks the database nothing."""
        return {
            "user": {"id": require_user(user_id)},
            "preferences": [],
            "expertise": [],
            "interests": [],
        }
