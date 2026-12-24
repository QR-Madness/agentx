"""Episodic memory: conversation history storage and retrieval.

The class lives in ``memory/postgres/episodic.py``; this is the name callers import it by.
"""

from .postgres.episodic import PgEpisodicMemory as EpisodicMemory

__all__ = ["EpisodicMemory"]
