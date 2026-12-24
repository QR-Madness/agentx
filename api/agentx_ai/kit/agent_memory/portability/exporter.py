"""Serialize a user's memory and its transcript into a MemoryExport.

Records are dumped as opaque property dicts (datetimes → ISO) sorted by ``id`` for
deterministic, diffable output. Relationships that aren't already encoded as
foreign-key-like props are captured as helper keys on the owning record (e.g. a
fact's ``entity_ids`` from its ABOUT edges, a goal's ``parent_goal_id`` from
SUBGOAL_OF). Two relationships join records that each stand alone, and are carried
as collections of their own: what relates two entities, and which conversations
mention an entity. The reads are the portability store's (``memory.backend``), the
transcript's included; this module shapes the envelope.
"""

from __future__ import annotations

import logging
from typing import Any, cast

from ..memory.backend import portability_store
from ..memory.portability_store import Collections
from ..query_utils import convert_all_datetimes
from .schema import MemoryExport, current_embedder_info

logger = logging.getLogger(__name__)


class MemoryExporter:
    """Reads the memory of one user (optionally a channel set) into a MemoryExport.

    ``channels`` (a list) wins over the legacy single ``channel`` when both are
    given. ``include_global=False`` makes the scope exact-match — no ``_global``
    nodes ride along — which is what Extract needs so the artifact reconciles
    1:1 against the wiped set; plain exports keep the inclusive default.
    """

    def __init__(
        self,
        user_id: str,
        channel: str | None = None,
        channels: list[str] | None = None,
        include_global: bool = True,
    ):
        self.user_id = user_id
        self.include_global = include_global
        # Normalize both spellings into one internal list (None = no filter).
        if channels is not None:
            chans = [c for c in channels if c not in (None, "")]
            self.channels: list[str] | None = (
                None if (not chans or "_all" in chans) else list(dict.fromkeys(chans))
            )
        elif channel in (None, "_all"):
            self.channels = None
        else:
            self.channels = [cast(str, channel)]
        # Back-compat single-channel view (used by the envelope + callers).
        self.channel = self.channels[0] if self.channels and len(self.channels) == 1 else None

    # -- helpers ---------------------------------------------------------

    def _node(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Normalize a record's property dict for JSON. Exports are text-only:
        the embedding is always dropped (regenerated on import), and so is a turn's
        mark that the embedder could not take its text (``embedding_refused_by``),
        which says something of this install's embedder, not of the turn. Every
        temporal property is converted to ISO so no raw ``datetime`` (e.g. a
        conversation's ``self_consolidated``) can break serialization."""
        d = convert_all_datetimes(dict(raw))
        d.pop("embedding", None)
        d.pop("embedding_refused_by", None)
        return d

    # -- node collections ------------------------------------------------

    def export(self) -> MemoryExport:
        """Read the scope's records and shape the envelope."""
        export = self.envelope(portability_store().read_collections(
            self.user_id, self.channels, include_global=self.include_global, vectors=False,
        ))
        logger.info("Memory export for user=%s channels=%s: %s",
                    self.user_id, self.channels or "_all", export.counts())
        return export

    def envelope(self, collections: Collections) -> MemoryExport:
        """The envelope of records as the store reads them: a list to each family, under
        the envelope's names."""
        return MemoryExport.model_validate({
            "user_id": self.user_id,
            "channel": self.channel,
            "channels": self.channels if self.channels and len(self.channels) > 1 else None,
            "embedder": current_embedder_info(),
            **{family: [self._node(record) for record in records] for family, records in collections.items()},
        })
