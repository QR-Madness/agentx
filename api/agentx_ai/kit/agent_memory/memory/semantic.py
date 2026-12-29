"""Semantic memory: ``memory_entities``, ``memory_facts`` and the ``memory_edges``
that join them.

- **Every call names a user**, the key facts included, and runs in that user's
  row-level-security scope.
- **An id belongs to its user.** An id is looked up among the user's own rows, and
  a link joins two of them.
- **Search is scoped, and complete** (``nearest_rows``). A recalled fact also
  carries its ``source_turn_id``, so a lead back to the conversation it came from
  can be drawn from any match.
- **Reading never waits on a writer.** A search stamps the rows it returns
  (``stamp_access``) and skips any that another transaction holds.
- **The keyword search ranks by the user's own facts.** Each keyword weighs by how
  rare it is among the facts being searched, not among every user's.
- **The neighborhood says what it follows:** relationships between entities, each
  related entity once, nearest first, and live facts only.
- **Forgetting is a state.** A forgotten fact has a time of forgetting and is
  otherwise as it was.
- **Rows come back without their vector**, and with times as ISO strings.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from collections.abc import Callable
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Entity, Fact, compute_claim_hash
from ..query_utils import convert_all_datetimes
from .scope import user_scope
from .sql import (
    COUNTS_FOR,
    SAID_AT,
    SHARED_WITH,
    channel_clause,
    embedder_name,
    nearest_rows,
    require_user,
    similarity,
    stamp_access,
    texts,
    vector_literal,
)

if TYPE_CHECKING:
    from ..audit import MemoryAuditLogger

logger = logging.getLogger(__name__)

# A fact that recall may return: not superseded, and not forgotten. Forgetting is
# a state of its own (`forgotten_at`), which a fact that has merely aged is not in.
_LIVE = "{f}superseded_at IS NULL AND {f}forgotten_at IS NULL"
# What became of a fact, for whoever looks through them all.
FACT_STATES = ("in_use", "replaced", "forgotten")
_STATE = ("CASE WHEN {f}forgotten_at IS NOT NULL THEN 'forgotten' "
          "WHEN {f}superseded_at IS NOT NULL THEN 'replaced' ELSE 'in_use' END")

# The salience of a fact that somebody marked ("remember this"). Nothing else raises a fact
# above the 0.5 it starts with, so with the default bar the marked ones are the key facts.
MARKED = 0.9
# The source of what was never learned: the words of a request to forget (`SemanticMemory.forget_claim`).
FORGET_REQUEST = "forget_request"
# How alike two wordings of one fact are at the least, as a plain cosine (the thresholds in the
# settings are on another scale, `sql.similarity`). Measured with bge-m3: the same thing in other
# words 0.78 to 1.0, two facts about one person seldom above 0.71. A changed value ("on Tuesday",
# "on Wednesday") is above 0.88, so this finds what may be meant and never says "the same".
ALIKE = 0.75
# So alike that two sentences say nearly the same (a plain cosine).
NEARLY_THE_SAME = 0.9

# What recall reads of a fact, and of an entity.
_RECALLED_FACT = "id, claim, confidence, source, channel, salience, temporal_context, source_turn_id"
_RECALLED_ENTITY = "id, name, type, description, salience, channel"
# An entity or a fact of the neighborhood, as a caller reads it. The vector, the owner and
# the properties are left out.
_GRAPH_ENTITY = (
    "id, name, type, aliases, description, salience, channel, first_seen, last_accessed, access_count"
)
_GRAPH_FACT = (
    "id, claim, claim_hash, confidence, source, source_turn_id, channel, created_at, "
    "last_accessed, access_count, salience, temporal_context"
)

# Lowercase letters and digits only, as `entity_slug` computes it. What
# counts as a letter is the database's own classification (in a `C`-locale database,
# the ASCII ones). The colons are escaped for SQLAlchemy, which reads a bare one as
# the start of a parameter.
_SLUG = r"regexp_replace(lower({}), '[^[\:alnum\:]]', '', 'g')"

# How many keywords one search weighs, and the saturation and length terms of
# BM25 at their usual settings. A fact is a sentence, so a keyword counts once.
_MAX_KEYWORDS = 24
_BM25_K1 = 1.2
_BM25_B = 0.75

# How many facts about one entity its neighborhood carries.
_FACTS_PER_ENTITY = 50


def _text(value: Any) -> str | None:
    """`value` if it is text, else nothing. An id, a name or a description can come
    straight from a model's JSON, where a number or a list may stand where a string
    was asked for. Such a value names no row, instead of failing the statement
    it is bound to."""
    return value if isinstance(value, str) else None


def _columns(alias: str, columns: str) -> str:
    """`columns`, each read from `alias`."""
    return ", ".join(f"{alias}.{name.strip()}" for name in columns.split(","))


_UPSERT_ENTITY = text("""
    INSERT INTO memory_entities
        (user_id, id, name, type, aliases, description, salience, properties, channel,
         access_count, embedding, embedder)
    VALUES
        (:user_id, :id, :name, :type, CAST(:aliases AS text[]), :description, :salience,
         CAST(:properties AS jsonb), :channel, 1, CAST(:embedding AS vector), :embedder)
    ON CONFLICT (user_id, id) DO UPDATE
       SET name = EXCLUDED.name,
           type = EXCLUDED.type,
           description = COALESCE(EXCLUDED.description, memory_entities.description),
           aliases = EXCLUDED.aliases || ARRAY(
               SELECT kept.alias
                 FROM unnest(memory_entities.aliases) WITH ORDINALITY AS kept(alias, place)
                WHERE kept.alias IS NOT NULL
                  AND NOT EXISTS (SELECT 1 FROM unnest(EXCLUDED.aliases) AS given(alias)
                                   WHERE given.alias = kept.alias)
                ORDER BY kept.place),
           embedding = COALESCE(EXCLUDED.embedding, memory_entities.embedding),
           embedder = CASE WHEN EXCLUDED.embedding IS NULL THEN memory_entities.embedder
                           ELSE EXCLUDED.embedder END,
           last_accessed = NOW(),
           access_count = memory_entities.access_count + 1
""")

_FIND_ENTITY = text(f"""
    SELECT id, name, type, aliases, description, channel, salience
      FROM memory_entities
     WHERE (channel = :channel OR channel = '_global')
       AND (lower(name) = lower(:needle)
            OR EXISTS (SELECT 1 FROM unnest(aliases) AS alias WHERE lower(alias) = lower(:needle))
            OR ({_SLUG.format(':needle')} <> '' AND (
                    {_SLUG.format('name')} = {_SLUG.format(':needle')}
                 OR EXISTS (SELECT 1 FROM unnest(aliases) AS alias
                             WHERE {_SLUG.format('alias')} = {_SLUG.format(':needle')}))))
     ORDER BY (lower(name) = lower(:needle)) DESC, salience DESC, last_accessed DESC, id
     LIMIT 1
""")  # noqa: S608 — a constant fragment; the name is bound

_ENTITY_NAME_ROWS = text("""
    SELECT id, name, type, aliases, salience
      FROM memory_entities
     WHERE channel = :channel OR channel = '_global'
     ORDER BY salience ASC, id
""")

_MERGE_ALIASES = text("""
    UPDATE memory_entities AS e
       SET aliases = e.aliases || ARRAY(
               SELECT fresh.alias
                 FROM (SELECT DISTINCT ON (lower(given.alias)) given.alias, given.place
                         FROM unnest(CAST(:aliases AS text[])) WITH ORDINALITY AS given(alias, place)
                        WHERE lower(given.alias) <> lower(e.name)
                          AND NOT EXISTS (SELECT 1 FROM unnest(e.aliases) AS held(alias)
                                           WHERE lower(held.alias) = lower(given.alias))
                        ORDER BY lower(given.alias), given.place) AS fresh
                ORDER BY fresh.place),
           description = COALESCE(e.description, :description),
           properties = CAST(:properties AS jsonb) || e.properties,
           last_accessed = NOW(),
           access_count = e.access_count + 1
     WHERE e.id = :entity_id
    RETURNING e.id
""")

_INSERT_FACT = text("""
    INSERT INTO memory_facts
        (user_id, id, claim, claim_hash, confidence, source, source_turn_id, channel,
         salience, temporal_context, supersedes_id, embedding, embedder)
    VALUES
        (:user_id, :id, :claim, :claim_hash, :confidence, :source, :source_turn_id, :channel,
         :salience, :temporal_context, :supersedes_id, CAST(:embedding AS vector), :embedder)
""")

# A fact is about entities of its own user, and only ones that exist.
_LINK_ABOUT = text("""
    INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel, props)
    SELECT f.user_id, 'fact', f.id, 'ABOUT', 'entity', e.id, f.channel, CAST(:props AS jsonb)
      FROM memory_facts f
      JOIN memory_entities e ON e.user_id = f.user_id AND e.id = ANY(CAST(:entity_ids AS text[]))
     WHERE f.id = :fact_id
    ON CONFLICT DO NOTHING
""")

_UNLINK_ABOUT = text("""
    DELETE FROM memory_edges
     WHERE src_type = 'fact' AND src_id = :fact_id AND rel = 'ABOUT'
       AND dst_type = 'entity' AND dst_id = :entity_id
""")

_FACT_ENTITIES = text("""
    SELECT e.id, e.name, e.type
      FROM memory_edges x
      JOIN memory_entities e ON e.user_id = x.user_id AND e.id = x.dst_id
     WHERE x.src_type = 'fact' AND x.src_id = :fact_id AND x.rel = 'ABOUT' AND x.dst_type = 'entity'
     ORDER BY x.created_at, e.id
""")

_ENTITY_NAMES_BY_FACT = text("""
    SELECT x.src_id AS fact_id, e.name
      FROM memory_edges x
      JOIN memory_entities e ON e.user_id = x.user_id AND e.id = x.dst_id
     WHERE x.src_type = 'fact' AND x.src_id = ANY(CAST(:fact_ids AS text[]))
       AND x.rel = 'ABOUT' AND x.dst_type = 'entity'
     ORDER BY x.src_id, e.name
""")

_SUPERSEDE = text("""
    UPDATE memory_facts
       SET superseded_at = :at, superseded_by_id = :new_id, confidence = 0.1
     WHERE id = :original_id
    RETURNING channel, salience
""")
# A fact that every chat knows is on record in `_global` and where it was said, and is one fact: what
# replaces it in one place replaces it in all of them. What another project knows is that project's.
_SUPERSEDE_COPIES = text(f"""
    UPDATE memory_facts same
       SET superseded_at = :at, superseded_by_id = :new_id, confidence = 0.1
      FROM memory_facts f
     WHERE f.id = :original_id AND same.user_id = f.user_id AND same.claim_hash = f.claim_hash
       AND same.superseded_at IS NULL AND same.forgotten_at IS NULL
       AND {SHARED_WITH.format(f='same.')}
       AND EXISTS (SELECT 1 FROM memory_facts shared
                    WHERE shared.user_id = f.user_id AND shared.claim_hash = f.claim_hash
                      AND shared.channel = '_global' AND (shared.id = f.id
                          OR (shared.superseded_at IS NULL AND shared.forgotten_at IS NULL)))
    RETURNING same.channel, same.salience
""")  # noqa: S608 — a constant fragment; values are bound
# What every chat knew is replaced for every chat, and not only where the new fact was said. What a
# project says stays there if another one had something like it forgotten since: the claim has not been
# compared with that, and nobody is asked here.
_SHARE = text(f"""
    INSERT INTO memory_facts
        (user_id, id, claim, claim_hash, confidence, source, source_turn_id, channel, salience,
         temporal_context, supersedes_id, promoted_from, promoted_at, embedding, embedder)
    SELECT user_id, :copy_id, claim, claim_hash, confidence, source, source_turn_id, '_global', salience,
           temporal_context, supersedes_id, ARRAY[channel], NOW(), embedding, embedder
      FROM memory_facts f
     WHERE id = :new_id AND superseded_at IS NULL AND forgotten_at IS NULL
       AND NOT EXISTS (SELECT 1 FROM memory_facts shared
                        WHERE shared.user_id = f.user_id AND shared.claim_hash = f.claim_hash
                          AND shared.channel = '_global'
                          AND shared.superseded_at IS NULL AND shared.forgotten_at IS NULL)
       AND NOT (starts_with(f.channel, '_project_') AND EXISTS (
               SELECT 1 FROM memory_facts gone
                WHERE gone.user_id = f.user_id AND gone.forgotten_at >= {SAID_AT}
                  AND starts_with(gone.channel, '_project_') AND gone.channel <> f.channel
                  AND (gone.claim_hash = f.claim_hash
                       OR (gone.embedder = f.embedder AND 1 - (gone.embedding <=> f.embedding) >= {ALIKE}))))
""")  # noqa: S608 — constant fragments; values are bound

_RECORD_SUPERSESSION = text("""
    INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel, props)
    VALUES (:user_id, 'fact', :new_id, 'SUPERSEDES', 'fact', :original_id, :channel, CAST(:props AS jsonb))
    ON CONFLICT DO NOTHING
""")

_COPY_ABOUT = text("""
    INSERT INTO memory_edges
        (user_id, src_type, src_id, rel, predicate, dst_type, dst_id, channel, confidence, props)
    SELECT user_id, src_type, :new_id, rel, predicate, dst_type, dst_id, channel, confidence, props
      FROM memory_edges x
     WHERE src_type = 'fact' AND src_id = :original_id AND rel = 'ABOUT' AND dst_type = 'entity'
       AND EXISTS (SELECT 1 FROM memory_entities e WHERE e.user_id = x.user_id AND e.id = x.dst_id)
    ON CONFLICT DO NOTHING
""")

_FACT_BY_ID = text(f"""
    SELECT {_STATE.format(f='f.')} AS state, f.id, f.claim, f.claim_hash, f.confidence, f.source, f.source_turn_id, f.channel,
           f.created_at, f.last_accessed, f.access_count, f.salience, f.temporal_context,
           f.superseded_at, f.superseded_by_id, f.forgotten_at, f.flagged_for_review,
           ARRAY(SELECT x.dst_id FROM memory_edges x
                   JOIN memory_entities e ON e.user_id = x.user_id AND e.id = x.dst_id
                  WHERE x.user_id = f.user_id AND x.src_type = 'fact' AND x.src_id = f.id
                    AND x.rel = 'ABOUT' AND x.dst_type = 'entity'
                  ORDER BY x.created_at, x.dst_id) AS entity_ids
      FROM memory_facts f
     WHERE f.id = :fact_id
""")  # noqa: S608 — a constant fragment; values are bound

_UPDATE_FACT = text("""
    UPDATE memory_facts
       SET claim = COALESCE(:claim, claim),
           claim_hash = COALESCE(:claim_hash, claim_hash),
           embedding = COALESCE(CAST(:embedding AS vector), embedding),
           embedder = COALESCE(:embedder, embedder),
           confidence = COALESCE(:confidence, confidence),
           source = COALESCE(:source, source),
           temporal_context = COALESCE(:temporal_context, temporal_context),
           salience = COALESCE(:salience, salience)
     WHERE id = :fact_id
    RETURNING id
""")

# With what says the same outside projects. A project's fact takes along only the copy that was
# made of it alone: what others said too stays theirs. And one that is out of use takes along none
# that is in use: the user has said that again since.
_DELETE_FACT = text(f"""
    DELETE FROM memory_facts same USING memory_facts f
     WHERE f.id = :fact_id AND same.user_id = f.user_id AND (same.id = f.id
        OR (same.claim_hash = f.claim_hash AND NOT starts_with(same.channel, '_project_')
            AND ({_LIVE.format(f='f.')} OR NOT {_LIVE.format(f='same.')})
            AND (NOT starts_with(f.channel, '_project_') OR same.promoted_from = ARRAY[f.channel])))
    RETURNING same.id
""")  # noqa: S608 — a constant fragment; values are bound
# A fact is forgotten by what it says, in all the memory that its channel shares (`SHARED_WITH`), and
# comes back the same way. Forgetting covers what was said until then, so the last time counts.
_FORGET = text(f"""
    UPDATE memory_facts
       SET forgotten_at = :at
     WHERE id = CAST(:fact_id AS text)
        OR (claim_hash = ANY(CAST(:claim_hashes AS text[])) AND superseded_at IS NULL AND {SHARED_WITH.format(f='')})
    RETURNING id
""")  # noqa: S608 — a constant fragment; values are bound
# The words of a request to forget are the agent's: they come back only by their id, which the user picks
# in the Memory drawer, and are the user's from then on.
_BRING_BACK = text(f"""
    UPDATE memory_facts
       SET forgotten_at = NULL, source = CASE source WHEN '{FORGET_REQUEST}' THEN 'user_stated' ELSE source END
     WHERE forgotten_at IS NOT NULL AND (id = CAST(:fact_id AS text)
        OR (claim_hash = ANY(CAST(:claim_hashes AS text[])) AND source IS DISTINCT FROM '{FORGET_REQUEST}'
            AND superseded_at IS NULL AND {SHARED_WITH.format(f='')}))
    RETURNING id
""")  # noqa: S608 — a constant fragment; values are bound
# "Ada: The user's sister" says what "User's sister is Ada" says. Nobody is asked here, so it has to say
# nearly the same: "User's sister Ada visits on Friday" is not far from it either.
_BLANK_DESCRIPTIONS = text(f"""
    UPDATE memory_entities e
       SET description = NULL
      FROM memory_facts f
     WHERE f.user_id = e.user_id AND f.id = ANY(CAST(:fact_ids AS text[]))
       AND e.description IS NOT NULL AND e.type <> 'Agent' AND {SHARED_WITH.format(f='e.')}
       AND e.embedder = f.embedder AND 1 - (e.embedding <=> f.embedding) >= {NEARLY_THE_SAME}
""")  # noqa: S608 — constants; values are bound
_BLANK_DESCRIPTION = text(f"""
    UPDATE memory_entities e SET description = NULL
     WHERE e.id = :entity_id AND {SHARED_WITH.format(f='e.')}
    RETURNING 1
""")  # noqa: S608 — a constant fragment; values are bound
_FORGOTTEN_CLAIMS, _FORGOTTEN_CLAIMS_THAT_COUNT = (text(f"""
    SELECT claim, forgotten_at FROM memory_facts
     WHERE forgotten_at IS NOT NULL AND {whose.format(f='')}
     ORDER BY forgotten_at DESC, id
     LIMIT 300
""") for whose in (SHARED_WITH, COUNTS_FOR))  # noqa: S608 — constant fragments; values are bound
_FACT_EXISTS = text("SELECT 1 FROM memory_facts WHERE id = :fact_id")
# Facts in use by id or by what they say, those of the channel named first before the others.
_FACTS_NAMED = text(f"""
    SELECT id, claim, source, channel, salience FROM memory_facts
     WHERE channel = ANY(CAST(:channels AS text[])) AND {_LIVE.format(f='')}
       AND (id = CAST(:fact_id AS text) OR claim_hash = ANY(CAST(:claim_hashes AS text[])))
     ORDER BY array_position(CAST(:channels AS text[]), channel), salience DESC, id
""")  # noqa: S608 — a constant fragment; values are bound

_ENTITY_BY_ID = text("""
    SELECT id, name, type, channel, salience, description, aliases,
           last_accessed, access_count, first_seen
      FROM memory_entities
     WHERE id = :entity_id
""")

_UPDATE_ENTITY = text("""
    UPDATE memory_entities
       SET name = COALESCE(:name, name),
           type = COALESCE(:type, type),
           description = COALESCE(:description, description),
           aliases = COALESCE(CAST(:aliases AS text[]), aliases),
           properties = COALESCE(CAST(:properties AS jsonb), properties),
           embedding = COALESCE(CAST(:embedding AS vector), embedding),
           embedder = COALESCE(:embedder, embedder)
     WHERE id = :entity_id
    RETURNING id
""")

_DELETE_ENTITY = text("DELETE FROM memory_entities WHERE id = :entity_id RETURNING id")

# Both ends must be the user's own entities. A second call for the same pair,
# relationship and predicate adds to what the first one recorded.
_RELATE = text("""
    INSERT INTO memory_edges
        (user_id, src_type, src_id, rel, predicate, dst_type, dst_id, channel, confidence, props)
    SELECT s.user_id, 'entity', s.id, :rel, :predicate, 'entity', t.id, :channel, :confidence,
           CAST(:props AS jsonb)
      FROM memory_entities s
      JOIN memory_entities t ON t.user_id = s.user_id
     WHERE s.id = :source_id AND t.id = :target_id
    ON CONFLICT (user_id, src_type, src_id, rel, predicate, dst_type, dst_id) DO UPDATE
       SET props = memory_edges.props || EXCLUDED.props,
           channel = EXCLUDED.channel,
           confidence = COALESCE(EXCLUDED.confidence, memory_edges.confidence)
""")

_ENTITY_FACTS = text("""
    SELECT f.id, f.claim, f.confidence, f.source, f.channel,
           NULLIF(f.promoted_from, '{}') AS promoted_from
      FROM memory_edges x
      JOIN memory_facts f ON f.user_id = x.user_id AND f.id = x.src_id
     WHERE x.src_type = 'fact' AND x.rel = 'ABOUT' AND x.dst_type = 'entity' AND x.dst_id = :entity_id
       AND f.superseded_at IS NULL AND f.forgotten_at IS NULL
     ORDER BY f.confidence DESC, f.id
     LIMIT 50
""")

# A relationship is called by its predicate where it has one ("works for"), else
# by its kind: the sweep stores every extracted relationship under one kind.
_ENTITY_RELATIONSHIPS = text("""
    SELECT COALESCE(NULLIF(x.predicate, ''), x.rel) AS type,
           t.id AS target_id, t.name AS target_name, t.type AS target_type
      FROM memory_edges x
      JOIN memory_entities t ON t.user_id = x.user_id AND t.id = x.dst_id
     WHERE x.src_type = 'entity' AND x.src_id = :entity_id AND x.dst_type = 'entity'
     ORDER BY x.created_at, t.id
     LIMIT 50
""")

# Each fact once: one that every chat knows is on record in several channels. What is about the past
# is left out, unless somebody marked it.
_SALIENT_FACTS = text(f"""
    SELECT id, claim, confidence, channel, salience, temporal_context
      FROM (SELECT DISTINCT ON (COALESCE(claim_hash, id))
                   id, claim, confidence, channel, salience, temporal_context, created_at
              FROM memory_facts
             WHERE channel = ANY(CAST(:channels AS text[])) AND {_LIVE.format(f='')}
               AND (COALESCE(temporal_context, 'current') <> 'past' OR salience >= {MARKED})
               AND salience >= :min_salience
               AND confidence >= :min_confidence
             ORDER BY COALESCE(claim_hash, id), salience DESC, confidence DESC, id) AS facts
     ORDER BY salience DESC, created_at DESC, confidence DESC, id
     LIMIT :limit
""")  # noqa: S608 — constants; values are bound

_SALIENT_ENTITIES = text("""
    SELECT id, name, type, channel, salience, description
      FROM memory_entities
     WHERE channel = ANY(CAST(:channels AS text[])) AND salience >= :min_salience
       AND description <> ''  -- a prompt leaves out a bare name
     ORDER BY salience DESC, last_accessed DESC, id
     LIMIT :limit
""")

_FACTS_ABOUT_ENTITIES = text(f"""
    SELECT {_columns('f', _RECALLED_FACT)},
           array_agg(e.name ORDER BY e.name) AS linked_entities
      FROM memory_edges x
      JOIN memory_facts f ON f.user_id = x.user_id AND f.id = x.src_id
      JOIN memory_entities e ON e.user_id = x.user_id AND e.id = x.dst_id
     WHERE x.src_type = 'fact' AND x.rel = 'ABOUT' AND x.dst_type = 'entity'
       AND x.dst_id = ANY(CAST(:entity_ids AS text[]))
       AND f.channel = ANY(CAST(:channels AS text[]))
       AND {_LIVE.format(f='f.')}
     GROUP BY f.user_id, f.id
     ORDER BY f.confidence DESC, f.salience DESC,
              min(array_position(CAST(:entity_ids AS text[]), e.id)), f.id
     LIMIT :limit
""")  # noqa: S608 — constant fragments; values are bound

# The entities one relationship away from `{node}`, in either direction, and what
# the relationship is called. Only relationships between two entities count.
_NEIGHBOURS = """
            SELECT x.dst_id AS other, COALESCE(NULLIF(x.predicate, ''), x.rel) AS relationship
              FROM memory_edges x
             WHERE x.user_id = {node}.user_id AND x.src_type = 'entity'
               AND x.src_id = {node}.{id} AND x.dst_type = 'entity'
            UNION ALL
            SELECT x.src_id, COALESCE(NULLIF(x.predicate, ''), x.rel)
              FROM memory_edges x
             WHERE x.user_id = {node}.user_id AND x.dst_type = 'entity'
               AND x.dst_id = {node}.{id} AND x.src_type = 'entity'
"""


def _row(mapping: Any) -> dict[str, Any]:
    """A row as a plain dict with its times as ISO strings, ready for JSON."""
    return convert_all_datetimes(dict(mapping))


def entity_slug(name: str) -> str:
    """Canonical entity-name slug: lowercase, alphanumerics only.

    Shared by `find_entity_by_name_or_alias` (Python side of the slug match)
    and the consolidation batch-local pending index (`_resolve_and_prepare_entities`)
    so in-batch and stored matching agree on what counts as "the same name".
    """
    return "".join(ch for ch in name.strip().lower() if ch.isalnum())


def _hashes(words: str) -> list[str]:
    """The hashes of a claim that says just `words`, with a full stop and without."""
    said = " ".join(words.split()).rstrip(" .")
    return [compute_claim_hash(said), compute_claim_hash(f"{said}.")] if said else []


class SemanticMemory:
    """Entities, facts and what joins them. See the module docstring."""

    def __init__(self, audit_logger: MemoryAuditLogger | None = None):
        """Args:
            audit_logger: Optional audit logger for operation tracking.
        """
        self._audit_logger = audit_logger

    def _validate_entity_type(self, entity_type: str) -> str:
        """
        Validate and sanitize entity type against allowed types.

        Args:
            entity_type: The entity type to validate

        Returns:
            Validated entity type (defaults to 'Entity' if invalid)
        """
        # Get allowed types from settings
        allowed_types = set(get_settings().entity_types)

        # Normalize: uppercase first letter, lowercase rest
        normalized = entity_type.strip().title().replace(" ", "").replace("_", "")

        if normalized in allowed_types:
            return normalized

        # Log warning but don't fail - use generic type
        logger.warning(
            f"Entity type '{entity_type}' not in allowed types {allowed_types}, "
            f"using 'Entity' instead"
        )
        return "Entity"

    # -- entities ---------------------------------------------------------

    def upsert_entity(self, entity: Entity, user_id: str | None = None, channel: str = "_global") -> Entity:
        """Create the user's entity, or refresh it: the new name and type replace
        the old, new aliases go in front of the ones it had, and a description or
        vector that is not given leaves the stored one alone. Its channel and
        salience are set when it is created and not moved by a later upsert."""
        user = require_user(user_id)
        with user_scope(user) as session:
            session.execute(_UPSERT_ENTITY, {
                "user_id": user,
                "id": entity.id,
                "name": entity.name,
                "type": self._validate_entity_type(entity.type),
                "aliases": list(entity.aliases),
                "description": entity.description,
                "salience": entity.salience,
                "properties": json.dumps(entity.properties or {}),
                "channel": channel,
                "embedding": vector_literal(entity.embedding),
                "embedder": embedder_name() if entity.embedding is not None else None,
            })
        return entity

    def find_entity_by_name_or_alias(
        self, name: str, user_id: str, channel: str = "_global",
    ) -> dict[str, Any] | None:
        """The user's entity in `channel` or ``_global`` that `name` matches: by its
        name or an alias, ignoring case, or by spelling, which ignores everything
        but letters and digits. An entity whose name it is wins; among the others,
        the most salient. None when there is none."""
        if not isinstance(name, str) or not name.strip():
            return None
        with user_scope(require_user(user_id)) as session:
            row = session.execute(
                _FIND_ENTITY, {"channel": channel, "needle": name.strip()},
            ).mappings().first()
        return dict(row) if row else None

    def entity_name_rows(self, user_id: str, channel: str) -> list[dict[str, Any]]:
        """Every entity of the user in `channel` and ``_global`` as ``id``, ``name``,
        ``type``, ``aliases`` and ``salience``, least salient first (so a caller building a
        name index lets the more salient entity overwrite the less)."""
        with user_scope(require_user(user_id)) as session:
            return [dict(row) for row in session.execute(_ENTITY_NAME_ROWS, {"channel": channel}).mappings()]

    def merge_entity_aliases(
        self,
        entity_id: str,
        user_id: str,
        aliases: list[str] | None = None,
        description: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> bool:
        """Add what is new to an entity and overwrite nothing: aliases it does not
        have under any capitalisation (its name included), a description if it has
        none, and the properties whose keys it lacks. False when the user has no
        such entity."""
        clean = [alias.strip() for alias in texts(aliases) if alias.strip()]
        with user_scope(require_user(user_id)) as session:
            found = session.execute(_MERGE_ALIASES, {
                "entity_id": _text(entity_id),
                "aliases": clean,
                "description": _text(description),
                # Anything but an object would turn the stored object into a list.
                "properties": json.dumps(properties if isinstance(properties, dict) else {}),
            }).first()
        return found is not None

    def get_entity_by_id(self, entity_id: str, user_id: str) -> dict[str, Any] | None:
        """One entity of the user's, or None (another user's included)."""
        with user_scope(require_user(user_id)) as session:
            row = session.execute(_ENTITY_BY_ID, {"entity_id": _text(entity_id)}).mappings().first()
        return _row(row) if row else None

    def update_entity(
        self,
        entity_id: str,
        user_id: str,
        *,
        name: str | None = None,
        type: str | None = None,
        description: str | None = None,
        aliases: list[str] | None = None,
        properties: dict[str, Any] | None = None,
        embedding: list[float] | None = None,
        channel: str = "_global",
    ) -> dict[str, Any] | None:
        """Set the fields that are given and leave the rest. `aliases` and
        `properties` replace what was there. The caller supplies a fresh vector
        when the name or description changes. Returns the entity, or None when the
        user has none by that id."""
        with user_scope(require_user(user_id)) as session:
            found = session.execute(_UPDATE_ENTITY, {
                "entity_id": _text(entity_id),
                "name": name,
                "type": self._validate_entity_type(type) if type is not None else None,
                "description": description,
                "aliases": aliases,
                "properties": json.dumps(properties) if properties is not None else None,
                "embedding": vector_literal(embedding),
                "embedder": embedder_name() if embedding is not None else None,
            }).first()
        if found is None:
            return None

        if self._audit_logger:
            given = {
                "name": name, "type": type, "description": description,
                "aliases": aliases, "properties": properties,
            }
            self._audit_logger.log_write(
                operation="update",
                memory_type="semantic",
                user_id=user_id,
                channel=channel,
                record_ids=[entity_id],
                metadata={
                    "entity_kind": "entity",
                    "fields_updated": [field for field, value in given.items() if value is not None],
                },
            )
        return self.get_entity_by_id(entity_id, user_id)

    def delete_entity(self, entity_id: str, user_id: str, channel: str = "_global") -> bool:
        """Delete the user's entity and every relationship it had (the facts about
        it stay). True when there was one."""
        with user_scope(require_user(user_id)) as session:
            deleted = session.execute(_DELETE_ENTITY, {"entity_id": _text(entity_id)}).first() is not None
        if deleted and self._audit_logger:
            self._audit_logger.log_write(
                operation="delete",
                memory_type="semantic",
                user_id=user_id,
                channel=channel,
                record_ids=[entity_id],
                metadata={"entity_kind": "entity"},
            )
        return deleted

    # -- facts ------------------------------------------------------------

    @staticmethod
    def _fact_row(fact: Fact, user: str, channel: str) -> dict[str, Any]:
        return {
            "user_id": user,
            "id": fact.id,
            "claim": fact.claim,
            "claim_hash": fact.claim_hash,
            "confidence": fact.confidence,
            "source": fact.source,
            "source_turn_id": fact.source_turn_id,
            "channel": channel,
            "salience": fact.salience,
            "temporal_context": fact.temporal_context,
            "supersedes_id": fact.supersedes_id,
            "embedding": vector_literal(fact.embedding),
            "embedder": embedder_name() if fact.embedding is not None else None,
        }

    @staticmethod
    def _link_about(session: Session, fact_id: str, entity_ids: list[str], method: str | None = None) -> None:
        if entity_ids:
            session.execute(_LINK_ABOUT, {
                "fact_id": fact_id,
                "entity_ids": list(entity_ids),
                "props": json.dumps({"method": method} if method else {}),
            })

    def store_fact(self, fact: Fact, user_id: str | None = None, channel: str = "_global") -> None:
        """Store a new fact for the user and link it to those of `fact.entity_ids`
        that are entities of that user."""
        user = require_user(user_id)
        with user_scope(user) as session:
            session.execute(_INSERT_FACT, self._fact_row(fact, user, channel))
            self._link_about(session, fact.id, fact.entity_ids)

    def supersede_fact(
        self,
        original_fact_id: str,
        new_fact: Fact,
        user_id: str,
        channel: str = "_global",
        reason: str = "user_correction",
        at: datetime | None = None,
    ) -> Fact | None:
        """Replace a fact with a corrected one, in one transaction: the original is
        marked superseded and drops to a confidence of 0.1, the new fact records
        what it supersedes and why, and takes over the original's entity links.
        One that every chat knew is replaced for all of them (`_SUPERSEDE_COPIES`), and
        ``_global`` gets the new fact as well. What replaces a key fact is one. `at` is
        when the new fact was said (now, without one): what was said before that is old.
        Returns the new fact, or None when the user has no fact by that id."""
        user = require_user(user_id)
        replaced = {
            "original_id": _text(original_fact_id), "new_id": new_fact.id, "channel": channel,
            "at": at or datetime.now(UTC),
        }
        with user_scope(user) as session:
            held = self._supersede(session, replaced)
            if not held:
                logger.warning(f"Cannot supersede: fact {original_fact_id} not found")
                return None
            new_fact.salience = max(new_fact.salience, *(fact.salience for fact in held))
            session.execute(
                _INSERT_FACT, {**self._fact_row(new_fact, user, channel), "supersedes_id": original_fact_id},
            )
            if channel != "_global" and any(fact.channel == "_global" for fact in held):
                session.execute(_SHARE, {"new_id": new_fact.id, "copy_id": str(uuid4())})
            session.execute(_RECORD_SUPERSESSION, {
                "user_id": user,
                "new_id": new_fact.id,
                "original_id": original_fact_id,
                "channel": channel,
                "props": json.dumps({"reason": reason}),
            })
            session.execute(_COPY_ABOUT, {"new_id": new_fact.id, "original_id": original_fact_id})

        logger.info(f"Superseded fact {original_fact_id} with {new_fact.id} (reason: {reason})")
        if self._audit_logger:
            self._audit_logger.log_write(
                operation="supersede",
                memory_type="semantic",
                record_ids=[new_fact.id],
                user_id=user_id,
                channel=channel,
                metadata={
                    "superseded_fact_id": original_fact_id,
                    "reason": reason,
                    "new_claim": new_fact.claim,
                },
            )
        return new_fact

    @staticmethod
    def _supersede(session: Session, replaced: dict[str, Any]) -> list[Any]:
        """Mark a fact and its copies replaced. Returns the ``channel`` and ``salience`` of each."""
        held = list(session.execute(_SUPERSEDE, replaced))
        return held + list(session.execute(_SUPERSEDE_COPIES, replaced)) if held else held

    def retire_fact(self, fact_id: str, by_id: str, user_id: str, channel: str, at: datetime | None = None) -> None:
        """Mark a fact and its copies replaced, like `supersede_fact`, by one that is on record already.
        That one may be out of use itself: the user has had it forgotten since."""
        with user_scope(require_user(user_id)) as session:
            held = self._supersede(session, {"original_id": fact_id, "new_id": by_id, "channel": channel, "at": at or datetime.now(UTC)})
            if channel != "_global" and any(fact.channel == "_global" for fact in held):
                session.execute(_SHARE, {"new_id": by_id, "copy_id": str(uuid4())})

    def get_fact_by_id(self, fact_id: str, user_id: str) -> dict[str, Any] | None:
        """One fact of the user's with the ids of the entities it is about, or
        None (another user's included)."""
        with user_scope(require_user(user_id)) as session:
            row = session.execute(_FACT_BY_ID, {"fact_id": _text(fact_id)}).mappings().first()
        return _row(row) if row else None

    def update_fact(
        self,
        fact_id: str,
        user_id: str,
        *,
        claim: str | None = None,
        claim_hash: str | None = None,
        embedding: list[float] | None = None,
        confidence: float | None = None,
        source: str | None = None,
        temporal_context: str | None = None,
        salience: float | None = None,
        channel: str = "_global",
    ) -> dict[str, Any] | None:
        """Set the fields that are given and leave the rest. The caller supplies a
        fresh vector and hash when the claim changes. Returns the fact, or None
        when the user has none by that id."""
        with user_scope(require_user(user_id)) as session:
            found = session.execute(_UPDATE_FACT, {
                "fact_id": _text(fact_id),
                "claim": claim,
                "claim_hash": claim_hash,
                "embedding": vector_literal(embedding),
                "embedder": embedder_name() if embedding is not None else None,
                "confidence": confidence,
                "source": source,
                "temporal_context": temporal_context,
                "salience": salience,
            }).first()
        if found is None:
            return None

        if self._audit_logger:
            given = {
                "claim": claim, "confidence": confidence, "source": source,
                "temporal_context": temporal_context, "salience": salience,
            }
            self._audit_logger.log_write(
                operation="update",
                memory_type="semantic",
                user_id=user_id,
                channel=channel,
                record_ids=[fact_id],
                metadata={
                    "entity_kind": "fact",
                    "fields_updated": [field for field, value in given.items() if value is not None],
                },
            )
        return self.get_fact_by_id(fact_id, user_id)

    def delete_fact(self, fact_id: str, user_id: str, channel: str = "_global") -> bool:
        """Delete the user's fact with its links and its copies (`_DELETE_FACT`). True when there was one."""
        with user_scope(require_user(user_id)) as session:
            deleted = list(session.execute(_DELETE_FACT, {"fact_id": _text(fact_id)}).scalars())
        if deleted and self._audit_logger:
            self._audit_logger.log_write(
                operation="delete",
                memory_type="semantic",
                user_id=user_id,
                channel=channel,
                record_ids=deleted,
                metadata={"entity_kind": "fact"},
            )
        return bool(deleted)

    def facts_named(
        self, user_id: str, channels: list[str], *, fact_id: str = "", claim: str = "",
    ) -> list[dict[str, Any]]:
        """The user's facts in use in `channels` with this id, or that say just `claim`, apart
        from case, spacing and a full stop. They come in the order of `channels`; each has
        its ``id``, ``claim``, ``source``, ``channel`` and ``salience``."""
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(_FACTS_NAMED, {
                "channels": channels, "fact_id": _text(fact_id), "claim_hashes": _hashes(claim),
            }).mappings().all()
        return [dict(row) for row in rows]

    def descriptions_near(self, embedding: list[float], user_id: str, limit: int) -> list[dict[str, Any]]:
        """The user's described people and things that are nearest to `embedding`, in all channels:
        ``id``, ``channel`` and ``claim``, which is what a prompt says of them. No agents."""
        with user_scope(require_user(user_id)) as session:
            rows = nearest_rows(
                session, table="memory_entities", columns="id, name, description, channel",
                where=" AND description IS NOT NULL AND type <> 'Agent'", params={}, embedding=embedding, limit=limit,
            )
        return [{"id": row["id"], "channel": row["channel"], "claim": f"{row['name']}: {row['description']}"} for row in rows]

    def blank_description(self, entity_id: str, user_id: str, channel: str) -> bool:
        """Empty the description of one person or thing in the memory that `channel` shares. Returns
        whether there is one by that id."""
        with user_scope(require_user(user_id)) as session:
            return session.execute(_BLANK_DESCRIPTION, {"entity_id": _text(entity_id), "channel": channel}).first() is not None

    def facts_near(self, embedding: list[float], user_id: str, limit: int) -> list[dict[str, Any]]:
        """The user's facts in use that are nearest to `embedding`, in all channels: ``id``, ``claim``,
        ``channel``. What says the same is one fact, except that what a project says
        too is another. That is no recall, so none is stamped as accessed."""
        with user_scope(require_user(user_id)) as session:
            rows = nearest_rows(
                session,
                table="memory_facts",
                columns="id, claim, channel",
                where=f" AND {_LIVE.format(f='')}",
                params={},
                embedding=embedding,
                limit=3 * limit,  # its copies are as close as the fact
            )
        near: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            row.pop("distance")
            project = row["channel"] if row["channel"].startswith("_project_") else ""
            near.setdefault((compute_claim_hash(row["claim"]), project), row)
        return list(near.values())[:limit]

    def bring_back_fact(self, fact_id: str, user_id: str) -> bool:
        """Put a forgotten fact back in use, with what says the same in the memory its channel
        shares. Returns whether it was forgotten. One that a newer fact has replaced stays replaced."""
        fact = self.get_fact_by_id(fact_id, user_id)
        return bool(fact and self._bring_back(user_id, fact["channel"], [fact["claim_hash"]], fact["id"]))

    def _bring_back(self, user_id: str, channel: str, claim_hashes: list[Any], fact_id: str = "") -> bool:
        with user_scope(require_user(user_id)) as session:
            named = {"fact_id": fact_id, "claim_hashes": texts(claim_hashes), "channel": channel}
            return session.execute(_BRING_BACK, named).first() is not None

    def forget_fact(self, fact_id: str, user_id: str, channel: str = "_global") -> dict[str, Any] | None:
        """Retire the user's fact from recall and keep it on record: it is no longer searched or
        among the key facts, and is still listed and readable by its id. So does what says the same
        in the memory its channel shares (`_FORGET`). Returns the fact, or None when the user has
        none by that id."""
        fact = self.get_fact_by_id(fact_id, user_id)
        if fact is None:
            return None
        self._forget(user_id, fact["channel"], [fact["claim_hash"]], fact["id"])
        return self.get_fact_by_id(fact["id"], user_id)

    def forget_claim(self, words: str, user_id: str, channel: str, embed: Callable[[str], list[float]]) -> bool:
        """Have what `words` say forgotten: the user's facts that say just that, in the memory that
        `channel` shares. With none on record the words themselves go there, forgotten from the
        start (`FORGET_REQUEST`), so that the learning pass does not learn them from what was said
        before: for a project in its own channel, otherwise in ``_global``. Returns whether memory
        knew it."""
        if self._forget(user_id, channel, _hashes(words)):
            return True
        request = Fact(claim=" ".join(words.split()), source=FORGET_REQUEST, embedding=embed(words))
        row = self._fact_row(request, user_id, channel if channel.startswith("_project_") else "_global")
        self._forget(user_id, channel, [], request.id, record=row)
        return False

    def _forget(
        self, user_id: str, channel: str, claim_hashes: list[Any], fact_id: str = "", record: dict[str, Any] | None = None,
    ) -> bool:
        """Mark the facts with these hashes, or by this id, as forgotten, and empty the descriptions that
        say the same. `record` is stored first: what is only there to be forgotten is never in use."""
        with user_scope(require_user(user_id)) as session:
            if record:
                session.execute(_INSERT_FACT, record)
            ids = list(session.execute(_FORGET, {
                "fact_id": fact_id, "claim_hashes": texts(claim_hashes), "channel": channel, "at": datetime.now(UTC),
            }).scalars())
            session.execute(_BLANK_DESCRIPTIONS, {"fact_ids": ids, "channel": channel})
        if ids and self._audit_logger:
            self._audit_logger.log_write(
                operation="update",
                memory_type="semantic",
                user_id=user_id,
                channel=channel,
                record_ids=ids,
                metadata={"entity_kind": "fact", "fields_updated": ["forgotten_at"]},
            )
        return bool(ids)

    def forgotten_claims(self, user_id: str, channel: str, *, to_learn: bool = False) -> list[tuple[str, datetime]]:
        """What the user has had forgotten in the memory that `channel` shares and when, the last first.
        `to_learn`: all that counts for what is learned there (`COUNTS_FOR`)."""
        claims = _FORGOTTEN_CLAIMS_THAT_COUNT if to_learn else _FORGOTTEN_CLAIMS
        with user_scope(require_user(user_id)) as session:
            return [(row.claim, row.forgotten_at) for row in session.execute(claims, {"channel": channel})]

    def link_fact_to_entity(
        self, fact_id: str, entity_id: str, user_id: str,
    ) -> list[dict[str, Any]] | None:
        """Record by hand that a fact is about an entity. Returns the entities the
        fact is then about (``id``, ``name``, ``type``), or None when the user has
        no such fact or no such entity."""
        with user_scope(require_user(user_id)) as session:
            if session.execute(_FACT_EXISTS, {"fact_id": _text(fact_id)}).first() is None:
                return None
            if session.execute(_ENTITY_BY_ID, {"entity_id": _text(entity_id)}).first() is None:
                return None
            self._link_about(session, fact_id, [entity_id], method="manual")
            return [dict(row) for row in session.execute(_FACT_ENTITIES, {"fact_id": fact_id}).mappings()]

    def unlink_fact_from_entity(
        self, fact_id: str, entity_id: str, user_id: str,
    ) -> list[dict[str, Any]] | None:
        """Remove the link between a fact and an entity. Returns the entities the
        fact is still about, or None when the user has no such fact."""
        with user_scope(require_user(user_id)) as session:
            if session.execute(_FACT_EXISTS, {"fact_id": _text(fact_id)}).first() is None:
                return None
            session.execute(_UNLINK_ABOUT, {"fact_id": fact_id, "entity_id": _text(entity_id)})
            return [dict(row) for row in session.execute(_FACT_ENTITIES, {"fact_id": fact_id}).mappings()]

    # -- recall -----------------------------------------------------------

    def vector_search_facts(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        min_confidence: float = 0.5,
        user_id: str | None = None,
        channel: str | None = None,
    ) -> list[dict[str, Any]]:
        """The user's `top_k` live facts nearest `query_embedding`, best first, at
        or above `min_confidence` (a named channel includes ``_global``). Each
        carries the names of the entities it is about, and is stamped as accessed."""
        scoped, params = channel_clause(channel)
        with user_scope(require_user(user_id)) as session:
            rows = nearest_rows(
                session,
                table="memory_facts",
                columns=_RECALLED_FACT,
                where=f"AND confidence >= :min_confidence AND {_LIVE.format(f='')}{scoped}",
                params={**params, "min_confidence": min_confidence},
                embedding=query_embedding,
                limit=top_k,
            )
            ids = [row["id"] for row in rows]
            about: dict[str, list[str]] = {}
            if ids:
                for link in session.execute(_ENTITY_NAMES_BY_FACT, {"fact_ids": ids}):
                    about.setdefault(link.fact_id, []).append(link.name)
            stamp_access(session, "memory_facts", ids)
        for row in rows:
            row["score"] = similarity(row.pop("distance"))
            row["entities"] = about.get(row["id"], [])
        return rows

    def vector_search_entities(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        user_id: str | None = None,
        channel: str | None = None,
    ) -> list[dict[str, Any]]:
        """The user's `top_k` entities nearest `query_embedding`, best first (a
        named channel includes ``_global``). Each is stamped as accessed."""
        scoped, params = channel_clause(channel)
        with user_scope(require_user(user_id)) as session:
            rows = nearest_rows(
                session,
                table="memory_entities",
                columns=_RECALLED_ENTITY,
                where=scoped,
                params=params,
                embedding=query_embedding,
                limit=top_k,
            )
            stamp_access(session, "memory_entities", [row["id"] for row in rows])
        for row in rows:
            row["score"] = similarity(row.pop("distance"))
        return rows

    def keyword_search_facts(
        self, keywords: str, user_id: str, channels: list[str], limit: int,
    ) -> list[dict[str, Any]]:
        """The user's live facts in `channels` that hold any of the space-separated
        `keywords`, best match first: the keyword arm of hybrid recall.

        Words match whole and without regard to case, as the fact's stored word
        list has them (``claim_tsv``, no stemming). The score is BM25 with each
        keyword counted once per fact: a keyword weighs by how rare it is among
        the facts being searched, and a short fact a little more than a long one.
        """
        words = list(dict.fromkeys(keywords.split()))[:_MAX_KEYWORDS]
        if not words or not channels:
            return []
        bound = {f"word_{n}": word for n, word in enumerate(words)}
        queries = [f"plainto_tsquery('simple', :{name})" for name in bound]
        # Row-level security keeps the match out of the word index (measured: it is
        # applied as a filter to the user's rows), so the user's facts are read
        # once, and that one pass also yields the statistics the weights need.
        query = text(f"""
            WITH scanned AS MATERIALIZED (
                SELECT id, length(claim_tsv) AS words,
                       CASE WHEN claim_tsv @@ ({' || '.join(queries)}) THEN claim_tsv END AS matched
                  FROM memory_facts
                 WHERE channel = ANY(CAST(:channels AS text[])) AND {_LIVE.format(f='')}
            ),
            corpus AS (
                SELECT CAST(count(*) AS double precision) AS size,
                       CAST(COALESCE(avg(words), 1) AS double precision) AS mean_words
                  FROM scanned
            ),
            keyword (n, query) AS (  -- each distinct word once, however it was written
                SELECT min(given.n), given.query
                  FROM (VALUES {', '.join(f'({n}, {q})' for n, q in enumerate(queries))}) AS given (n, query)
                 WHERE numnode(given.query) > 0
                 GROUP BY given.query
            ),
            held AS MATERIALIZED (
                SELECT scanned.id, scanned.words, keyword.n
                  FROM scanned
                  JOIN keyword ON scanned.matched @@ keyword.query
                 WHERE scanned.matched IS NOT NULL
            ),
            weight AS (
                SELECT held.n,
                       ln(1 + (corpus.size - count(*) + 0.5) / (count(*) + 0.5)) AS rarity
                  FROM held CROSS JOIN corpus
                 GROUP BY held.n, corpus.size
            ),
            scored AS (
                SELECT held.id,
                       sum(weight.rarity * {_BM25_K1 + 1} / (1 + {_BM25_K1} * (
                           {1 - _BM25_B} + {_BM25_B} * held.words / corpus.mean_words
                       ))) AS score
                  FROM held
                  JOIN weight ON weight.n = held.n
                 CROSS JOIN corpus
                 GROUP BY held.id
                 ORDER BY score DESC, held.id
                 LIMIT :limit
            )
            SELECT {_columns('f', _RECALLED_FACT)}, scored.score
              FROM scored
              JOIN memory_facts f ON f.id = scored.id
             ORDER BY scored.score DESC, f.id
        """)  # noqa: S608 — constant fragments and numbered placeholders; values are bound
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(
                query, {**bound, "channels": list(channels), "limit": max(0, int(limit))},
            ).mappings().all()
        return [dict(row) for row in rows]

    def get_facts_about_entities(
        self, entity_ids: list[str], user_id: str, channels: list[str], limit: int,
    ) -> list[dict[str, Any]]:
        """The user's live facts in `channels` that are about any of the entities,
        most confident first, each with the names of those entities it is about
        (``linked_entities``). `entity_ids` are in order of preference, best first:
        among facts of equal confidence and salience, a fact about an earlier
        entity comes first, so `limit` cuts the facts of the later ones."""
        if not entity_ids or not channels:
            return []
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(_FACTS_ABOUT_ENTITIES, {
                "entity_ids": texts(entity_ids),
                "channels": list(channels),
                "limit": max(0, int(limit)),
            }).mappings().all()
        return [dict(row) for row in rows]

    def get_salient_facts(
        self,
        channels: list[str],
        *,
        limit: int = 8,
        min_salience: float = 0.6,
        min_confidence: float = 0.0,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """The user's most salient current facts in `channels`: the key facts that
        ride every turn, each once, the newest first among equals. Superseded and
        forgotten facts are left out, and facts about the past that nobody marked."""
        if not channels:
            return []
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(_SALIENT_FACTS, {
                "channels": list(channels),
                "limit": max(0, int(limit)),
                "min_salience": min_salience,
                "min_confidence": min_confidence,
            }).mappings().all()
        return [dict(row) for row in rows]

    def get_salient_entities(
        self,
        channels: list[str],
        *,
        limit: int = 8,
        min_salience: float = 0.6,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """The user's most salient entities in `channels`, to go with
        `get_salient_facts`."""
        if not channels:
            return []
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(_SALIENT_ENTITIES, {
                "channels": list(channels),
                "limit": max(0, int(limit)),
                "min_salience": min_salience,
            }).mappings().all()
        return [dict(row) for row in rows]

    # -- relationships ----------------------------------------------------

    def create_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        properties: dict[str, Any] | None = None,
        user_id: str | None = None,
        channel: str = "_global",
    ) -> None:
        """Relate two of the user's entities. `rel_type` is the kind of
        relationship; a ``type`` among `properties` is its predicate ("works for"), and
        a numeric ``confidence`` its confidence. Two entities can be related in
        more than one way; the same way twice adds to what was recorded. Nothing
        happens when either entity is not the user's."""
        if not rel_type or not rel_type.strip():
            raise ValueError("a relationship needs a type")
        props = dict(properties or {})
        predicate = str(props.pop("type", None) or "")
        confidence = props.pop("confidence", None)
        with user_scope(require_user(user_id)) as session:
            session.execute(_RELATE, {
                "source_id": _text(source_id),
                "target_id": _text(target_id),
                "rel": rel_type.strip(),
                "predicate": predicate,
                "channel": channel,
                "confidence": float(confidence) if isinstance(confidence, (int, float)) else None,
                "props": json.dumps(props),
            })

    def get_entity_graph(
        self,
        entity_ids: list[str],
        depth: int = 2,
        user_id: str | None = None,
        channel: str | None = None,
        max_related: int = 50,
    ) -> dict[str, Any]:
        """The neighborhood of the user's entities `entity_ids`: the entities
        themselves, the entities related to them within `depth` relationships (at
        most 3), and the live facts about them.

        Each starting entity brings its `max_related` (at most 100) nearest related
        entities, and an entity that several of them reach appears once: with its
        shortest path (``path_length``) and the name of that path's last
        relationship, nearest first and then most salient. Only relationships
        between entities are followed. `channel` filters all three (a named channel
        includes ``_global``).
        """
        depth = max(1, min(int(depth), 3))
        max_related = max(1, min(int(max_related), 100))
        user = require_user(user_id)
        if not entity_ids:
            return {"entities": [], "related": [], "facts": []}

        origin_scope, origin_params = channel_clause(channel)
        related_scope, _ = channel_clause(channel, column="e.channel")
        fact_scope, _ = channel_clause(channel, column="f.channel")
        params = {**origin_params, "entity_ids": texts(entity_ids)}

        origins = text(f"""
            SELECT {_GRAPH_ENTITY} FROM memory_entities
             WHERE id = ANY(CAST(:entity_ids AS text[])) {origin_scope}
             ORDER BY id
        """)  # noqa: S608 — constant fragments; values are bound
        related = text(f"""
            WITH RECURSIVE origin AS (
                SELECT user_id, id FROM memory_entities
                 WHERE id = ANY(CAST(:entity_ids AS text[])) {origin_scope}
            ),
            walk (user_id, origin_id, entity_id, relationship, path_length) AS (
                SELECT o.user_id, o.id, n.other, n.relationship, 1
                  FROM origin o
                 CROSS JOIN LATERAL ({_NEIGHBOURS.format(node='o', id='id')}) AS n
                UNION
                SELECT w.user_id, w.origin_id, n.other, n.relationship, w.path_length + 1
                  FROM walk w
                 CROSS JOIN LATERAL ({_NEIGHBOURS.format(node='w', id='entity_id')}) AS n
                 WHERE w.path_length < :depth
            ),
            reached AS (  -- from each starting entity, every entity once, by its shortest path
                SELECT DISTINCT ON (origin_id, entity_id)
                       user_id, origin_id, entity_id, relationship, path_length
                  FROM walk
                 WHERE entity_id <> origin_id
                 ORDER BY origin_id, entity_id, path_length, relationship
            ),
            ranked AS (
                SELECT r.relationship, r.path_length, {_columns('e', _GRAPH_ENTITY)},
                       row_number() OVER (
                           PARTITION BY r.origin_id ORDER BY r.path_length, e.salience DESC, e.id
                       ) AS place
                  FROM reached r
                  JOIN memory_entities e ON e.user_id = r.user_id AND e.id = r.entity_id
                 WHERE TRUE {related_scope}
            ),
            kept AS (  -- each starting entity's own nearest, then each entity once
                SELECT DISTINCT ON (id) relationship, path_length, {_GRAPH_ENTITY}
                  FROM ranked
                 WHERE place <= :max_related
                 ORDER BY id, path_length, relationship
            )
            SELECT relationship, path_length, {_GRAPH_ENTITY}
              FROM kept
             ORDER BY path_length, salience DESC, id
        """)  # noqa: S608 — constant fragments; values are bound
        facts = text(f"""
            SELECT {_GRAPH_FACT} FROM (
                SELECT DISTINCT ON (about.id) {_columns('about', _GRAPH_FACT)}
                  FROM (
                      SELECT {_columns('f', _GRAPH_FACT)},
                             row_number() OVER (
                                 PARTITION BY x.dst_id ORDER BY f.confidence DESC, f.salience DESC, f.id
                             ) AS place
                        FROM memory_edges x
                        JOIN memory_facts f ON f.user_id = x.user_id AND f.id = x.src_id
                       WHERE x.src_type = 'fact' AND x.rel = 'ABOUT' AND x.dst_type = 'entity'
                         AND x.dst_id = ANY(CAST(:found AS text[]))
                         AND {_LIVE.format(f='f.')} {fact_scope}
                  ) AS about
                 WHERE about.place <= {_FACTS_PER_ENTITY}
                 ORDER BY about.id
            ) AS fact
             ORDER BY confidence DESC, salience DESC, id
        """)  # noqa: S608 — constant fragments; values are bound

        with user_scope(user) as session:
            found = [_row(row) for row in session.execute(origins, params).mappings()]
            if not found:
                return {"entities": [], "related": [], "facts": []}
            around = session.execute(
                related, {**params, "depth": depth, "max_related": max_related},
            ).mappings().all()
            about = session.execute(
                facts, {**origin_params, "found": [entity["id"] for entity in found]},
            ).mappings().all()

        related_entities = []
        for row in around:
            entity = _row(row)
            related_entities.append({
                "entity": entity,
                "relationship": entity.pop("relationship"),
                "path_length": entity.pop("path_length"),
            })
        return {
            "entities": found,
            "related": related_entities,
            "facts": [_row(row) for row in about],
        }

    def get_entity_facts_and_relationships(
        self, entity_id: str, user_id: str, depth: int = 2,
    ) -> dict[str, Any]:
        """An entity of the user's with the facts in use about it (most confident first,
        at most 50) and its relationships to other entities (at most 50, each with
        its name and its target). `depth` is accepted and not used."""
        with user_scope(require_user(user_id)) as session:
            entity = session.execute(_ENTITY_BY_ID, {"entity_id": _text(entity_id)}).mappings().first()
            if entity is None:
                return {"entity": None, "facts": [], "relationships": []}
            facts = session.execute(_ENTITY_FACTS, {"entity_id": entity_id}).mappings().all()
            relationships = session.execute(_ENTITY_RELATIONSHIPS, {"entity_id": entity_id}).all()
        return {
            "entity": _row(entity),
            "facts": [dict(fact) for fact in facts],
            "relationships": [
                {
                    "type": rel.type,
                    "target": {"id": rel.target_id, "name": rel.target_name, "type": rel.target_type},
                }
                for rel in relationships
            ],
        }

    # -- listings ---------------------------------------------------------

    def list_entities(
        self,
        user_id: str,
        channel: str = "_global",
        offset: int = 0,
        limit: int = 20,
        search: str | None = None,
        entity_type: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """A page of the user's entities and how many there are in all, most
        salient first. ``_all`` is every channel, a named channel includes
        ``_global``, and anything else is ``_global`` alone. `search` is a part of
        the name, ignoring case; `entity_type` is the exact type."""
        where, params = channel_clause(channel or "_global")
        if search:
            where += " AND strpos(lower(name), lower(:search)) > 0"
            params["search"] = search
        if entity_type:
            where += " AND type = :entity_type"
            params["entity_type"] = entity_type
        counted = text(f"SELECT count(*) FROM memory_entities WHERE TRUE {where}")  # noqa: S608 — constant fragments
        page = text(f"""
            SELECT id, name, type, channel, salience, description, last_accessed, access_count, first_seen
              FROM memory_entities
             WHERE TRUE {where}
             ORDER BY salience DESC, last_accessed DESC, id
            OFFSET :offset LIMIT :limit
        """)  # noqa: S608 — constant fragments; values are bound
        with user_scope(require_user(user_id)) as session:
            total = session.execute(counted, params).scalar_one()
            rows = session.execute(
                page, {**params, "offset": max(0, int(offset)), "limit": max(0, int(limit))},
            ).mappings().all()
        return [_row(row) for row in rows], int(total)

    def list_facts(
        self,
        user_id: str,
        channel: str = "_global",
        offset: int = 0,
        limit: int = 20,
        min_confidence: float = 0.0,
        search: str | None = None,
        state: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """A page of the user's facts and how many there are in all, most
        confident first, each with the entities it is about (``entity_ids`` and
        ``entities`` as ``id``, ``name``, ``type``). Channels and `search` as in
        `list_entities`. With `state`, one of `FACT_STATES`, only those; without, facts
        that were replaced or forgotten are listed too. A replaced one comes with the
        claim that took its place (``replaced_by``)."""
        where, params = self._listed_facts(channel, min_confidence, search)
        if state:
            where += f" AND {_STATE.format(f='f.')} = :state"
            params["state"] = state
        counted = text(f"""
            SELECT count(*) FROM memory_facts f WHERE f.confidence >= :min_confidence {where}
        """)  # noqa: S608 — constant fragments; values are bound
        # The page is cut first, so the entities are gathered for its rows only.
        page = text(f"""
            WITH page AS (
                SELECT f.user_id, f.id, f.claim, f.confidence, f.source, f.channel,
                       f.source_turn_id, f.created_at, NULLIF(f.promoted_from, '{{}}') AS promoted_from,
                       f.salience, f.superseded_at, f.superseded_by_id, f.forgotten_at
                  FROM memory_facts f
                 WHERE f.confidence >= :min_confidence {where}
                 ORDER BY f.confidence DESC, f.created_at DESC, f.id
                OFFSET :offset LIMIT :limit
            )
            SELECT page.id, page.claim, page.confidence, page.source, page.channel,
                   page.source_turn_id, page.created_at, page.promoted_from, page.salience,
                   {_STATE.format(f='page.')} AS state, newer.claim AS replaced_by,
                   COALESCE(about.entities, CAST('[]' AS jsonb)) AS entities
              FROM page
              LEFT JOIN memory_facts newer ON newer.user_id = page.user_id AND newer.id = page.superseded_by_id
              LEFT JOIN LATERAL (
                  SELECT jsonb_agg(
                             jsonb_build_object('id', e.id, 'name', e.name, 'type', e.type)
                             ORDER BY x.created_at, e.id
                         ) AS entities
                    FROM memory_edges x
                    JOIN memory_entities e ON e.user_id = x.user_id AND e.id = x.dst_id
                   WHERE x.user_id = page.user_id AND x.src_type = 'fact' AND x.src_id = page.id
                     AND x.rel = 'ABOUT' AND x.dst_type = 'entity'
              ) AS about ON TRUE
             ORDER BY page.confidence DESC, page.created_at DESC, page.id
        """)  # noqa: S608 — constant fragments; values are bound
        with user_scope(require_user(user_id)) as session:
            total = session.execute(counted, params).scalar_one()
            rows = session.execute(
                page, {**params, "offset": max(0, int(offset)), "limit": max(0, int(limit))},
            ).mappings().all()
        facts = []
        for row in rows:
            fact = _row(row)
            fact["entity_ids"] = [entity["id"] for entity in fact["entities"]]
            facts.append(fact)
        return facts, int(total)

    def count_facts(
        self, user_id: str, channel: str = "_global", min_confidence: float = 0.0, search: str | None = None,
    ) -> dict[str, int]:
        """How many of the user's facts are in each of the `FACT_STATES`, among those that
        `list_facts` lists for the same arguments."""
        where, params = self._listed_facts(channel, min_confidence, search)
        counted = text(f"""
            SELECT {_STATE.format(f='f.')} AS state, count(*) AS facts
              FROM memory_facts f WHERE f.confidence >= :min_confidence {where} GROUP BY 1
        """)  # noqa: S608 — constant fragments; values are bound
        with user_scope(require_user(user_id)) as session:
            found = {row["state"]: int(row["facts"]) for row in session.execute(counted, params).mappings()}
        return {state: found.get(state, 0) for state in FACT_STATES}

    @staticmethod
    def _listed_facts(channel: str, min_confidence: float, search: str | None) -> tuple[str, dict[str, Any]]:
        """The conditions of `list_facts` and `count_facts`, and what they bind."""
        where, params = channel_clause(channel or "_global", column="f.channel")
        params["min_confidence"] = min_confidence
        if search:
            where += " AND strpos(lower(f.claim), lower(:search)) > 0"
            params["search"] = search
        return where, params

