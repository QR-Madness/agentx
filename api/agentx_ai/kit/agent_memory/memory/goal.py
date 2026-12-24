"""Goal memory: user goals and objectives.

The class lives in ``memory/postgres/goal.py``; this is the name callers import it by.
"""

from .postgres.goal import PgGoalMemory as GoalMemory

__all__ = ["GoalMemory"]
