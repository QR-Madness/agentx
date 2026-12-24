"""Envelope schema for memory import/export.

The export is a single versioned JSON object. Nodes are carried as opaque
property dicts (so the export survives additive schema changes) keyed by their
stable ``id``; edges that are *not* reconstructable from foreign-key-like props
already on the nodes are carried explicitly.

Honors the v0.20 "migratable across platforms" rule: ``schema_version`` gates
imports and ``embedder`` records the vectorizer so an importer can decide
restore-vs-recompute.
"""

from __future__ import annotations

from datetime import datetime, UTC
from typing import Any

from pydantic import BaseModel, Field

from ..config import get_settings

# Bump only on a breaking change to the envelope shape. Importers reject an
# unknown (newer) version rather than silently mis-reading it.
# v2: procedures collection + multi-channel `channels` — older builds would
# silently drop procedures on import, so this is a hard gate, not additive.
# v3: `entity_relationships` and `entity_mentions`. A v2 export dropped both, so
# entities came back unrelated and no conversation mentioned them; an older
# build would drop them again on import, hence the gate. A v2 envelope still
# imports: it has neither list.
SCHEMA_VERSION = 3


class EmbedderInfo(BaseModel):
    """Identifies the vectorizer used for the exported embeddings."""

    provider_model: str  # e.g. "local:BAAI/bge-m3" or "openai:text-embedding-3-small"
    dimensions: int


def current_embedder_info() -> EmbedderInfo:
    """Describe the currently-configured embedder without loading the model.

    Uses the configured (not auto-detected) dimensions so callers don't pay a
    model load just to stamp the envelope; the importer compares this against
    the export's recorded dimensions to decide whether to recompute vectors.
    """
    settings = get_settings()
    provider = settings.embedding_provider
    model = (
        settings.embedding_model
        if provider == "openai"
        else settings.local_embedding_model
    )
    return EmbedderInfo(
        provider_model=f"{provider}:{model}",
        dimensions=settings.embedding_dimensions,
    )


class MemoryExport(BaseModel):
    """Round-trippable snapshot of a user's memory graph (optionally one channel)."""

    schema_version: int = SCHEMA_VERSION
    exported_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    user_id: str
    channel: str | None = None  # None / "_all" = every channel for the user
    channels: list[str] | None = None  # multi-channel selection (v2); `channel` stays for single/all
    # Exports are text-only — embeddings are always regenerated on import.
    # `embedder` records which model the source ran, as provenance only.
    embedder: EmbedderInfo

    # Node collections — each item is the node's full property dict (datetimes
    # as ISO strings), plus a couple of relationship-derived helper keys noted
    # inline below.
    conversations: list[dict[str, Any]] = Field(default_factory=list)
    turns: list[dict[str, Any]] = Field(default_factory=list)  # + "conversation_id"
    entities: list[dict[str, Any]] = Field(default_factory=list)
    facts: list[dict[str, Any]] = Field(default_factory=list)  # + "entity_ids"
    goals: list[dict[str, Any]] = Field(default_factory=list)
    strategies: list[dict[str, Any]] = Field(default_factory=list)  # + "tool_sequence", "succeeded_in", "failed_in"
    procedures: list[dict[str, Any]] = Field(default_factory=list)  # + "conversation_ids" (DISTILLED_FROM)
    tool_invocations: list[dict[str, Any]] = Field(default_factory=list)  # + "conversation_id"

    # Edge collections (v3): the relationships between two records that each have a
    # life of their own, so neither can carry the other as a helper key. Each item is
    # the edge's own property dict plus the ids of its ends. An edge is exported when
    # either end is in the channels the export names (or both ends ride along with
    # them), and imported when both ends are the importing user's.
    #   entity_relationships: + "source_id", "target_id", "rel" (the kind of
    #     relationship, RELATES_TO when extraction found it); "type" is its meaning
    #     ("works for"), with "confidence", "channel" and "created_at" where known.
    #   entity_mentions: + "conversation_id", "entity_id".
    entity_relationships: list[dict[str, Any]] = Field(default_factory=list)
    entity_mentions: list[dict[str, Any]] = Field(default_factory=list)

    # The transcript's rows (they carry what a turn does not: model, metadata, cost).
    pg_conversation_logs: list[dict[str, Any]] = Field(default_factory=list)
    # Read from a file, never written: a file exported by a release whose memory ran
    # on the graph store has each tool call's input, output and error here, apart from
    # its row in `tool_invocations`. An import joins the two.
    pg_tool_invocations: list[dict[str, Any]] = Field(default_factory=list)

    def counts(self) -> dict[str, int]:
        """Per-collection item counts (for CLI/UI summaries)."""
        return {
            "conversations": len(self.conversations),
            "turns": len(self.turns),
            "entities": len(self.entities),
            "facts": len(self.facts),
            "goals": len(self.goals),
            "strategies": len(self.strategies),
            "procedures": len(self.procedures),
            "tool_invocations": len(self.tool_invocations),
            "entity_relationships": len(self.entity_relationships),
            "entity_mentions": len(self.entity_mentions),
            "pg_conversation_logs": len(self.pg_conversation_logs),
            "pg_tool_invocations": len(self.pg_tool_invocations),
        }
