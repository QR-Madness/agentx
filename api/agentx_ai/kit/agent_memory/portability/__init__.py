"""Scriptable memory import/export (round-trippable JSON, stable IDs).

This package serializes a user's memory (episodic, semantic, procedural, goals)
plus the conversation transcript into a single versioned envelope, and re-imports
it idempotently: every record is written by what names it (its stable id, a transcript
row's conversation and place, an edge's two ends and kind). Exports are text-only —
embeddings are regenerated from text on import, so files are small, deterministic,
diffable, and portable across embedding models.

Public surface:
    - ``SCHEMA_VERSION`` / ``MemoryExport`` (envelope)
    - ``MemoryExporter`` / ``MemoryImporter``
    - ``extract_memory`` / ``ExtractReceipt`` — Extract: export with verified
      deletion (export → write → verify → wipe → receipt; wipe never first)
    - ``current_embedder_info`` (provider/model + dims for the envelope)
    - ``cluster`` — cluster-wide snapshot/wipe/restore shared by the eval harnesses
"""

from . import cluster
from .schema import SCHEMA_VERSION, MemoryExport, EmbedderInfo, current_embedder_info
from .exporter import MemoryExporter
from .importer import MemoryImporter, ImportMode
from .extract import ExtractError, ExtractReceipt, extract_memory

__all__ = [
    "SCHEMA_VERSION",
    "MemoryExport",
    "EmbedderInfo",
    "current_embedder_info",
    "MemoryExporter",
    "MemoryImporter",
    "ImportMode",
    "ExtractError",
    "ExtractReceipt",
    "extract_memory",
    "cluster",
]
