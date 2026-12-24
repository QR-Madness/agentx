"""Semantic memory: entities, facts, and conceptual knowledge.

The class lives in ``memory/postgres/semantic.py``; this is the name callers import it by.
"""

from .postgres.semantic import entity_slug, PgSemanticMemory as SemanticMemory

__all__ = ["SemanticMemory", "entity_slug"]
