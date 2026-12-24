"""Semantic memory - entities, facts, and conceptual knowledge."""

import json
import logging
from typing import Any, TYPE_CHECKING, cast

from typing import LiteralString

from ..models import Entity, Fact
from ..connections import Neo4jConnection
from ..config import get_settings
from ..query_utils import CypherFilterBuilder, convert_all_datetimes, convert_record_datetimes

if TYPE_CHECKING:
    from ..audit import MemoryAuditLogger

logger = logging.getLogger(__name__)


def entity_slug(name: str) -> str:
    """Canonical entity-name slug: lowercase, alphanumerics only.

    Shared by `find_entity_by_name_or_alias` (Python side of the slug match)
    and the consolidation batch-local pending index (`_resolve_and_prepare_entities`)
    so in-batch and graph matching agree on what counts as "the same name".
    """
    return "".join(ch for ch in name.strip().lower() if ch.isalnum())


def _escape_lucene(text: str) -> str:
    """Escape the characters the graph's full-text query parser gives meaning to."""
    for char in r'+-&|!(){}[]^"~*?:\/':
        text = text.replace(char, f"\\{char}")
    return text


class SemanticMemory:
    """Handles entities, facts, and conceptual knowledge."""

    def __init__(self, audit_logger: MemoryAuditLogger | None = None):
        """Initialize semantic memory.

        Args:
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

    def upsert_entity(self, entity: Entity, user_id: str | None = None, channel: str = "_global") -> Entity:
        """
        Create or update an entity.

        Args:
            entity: Entity object to upsert
            user_id: User ID for linking
            channel: Memory channel

        Returns:
            Updated entity object
        """
        # Validate entity type against whitelist to prevent arbitrary label creation
        validated_type = self._validate_entity_type(entity.type)

        with Neo4jConnection.session() as session:
            # Use MERGE for idempotent upsert
            # Store type as property (not dynamic label) for safety
            session.run("""
                MERGE (e:Entity {id: $id})
                ON CREATE SET
                    e.name = $name,
                    e.type = $type,
                    e.aliases = $aliases,
                    e.description = $description,
                    e.embedding = $embedding,
                    e.salience = $salience,
                    e.user_id = $user_id,
                    e.channel = $channel,
                    e.first_seen = datetime(),
                    e.last_accessed = datetime(),
                    e.access_count = 1,
                    e.properties = $properties
                ON MATCH SET
                    e.name = $name,
                    e.type = $type,
                    e.description = coalesce($description, e.description),
                    e.embedding = coalesce($embedding, e.embedding),
                    e.aliases = $aliases + [x IN e.aliases WHERE NOT x IN $aliases],
                    e.last_accessed = datetime(),
                    e.access_count = e.access_count + 1

                // Link to user
                WITH e
                MERGE (u:User {id: $user_id})
                MERGE (u)-[:HAS_ENTITY]->(e)

                RETURN e
            """,
                id=entity.id,
                name=entity.name,
                type=validated_type,
                aliases=entity.aliases,
                description=entity.description,
                embedding=entity.embedding,
                salience=entity.salience,
                properties=json.dumps(entity.properties) if entity.properties else None,
                user_id=user_id,
                channel=channel
            ).consume()  # Ensure transaction commits
        return entity

    def find_entity_by_name_or_alias(
        self,
        name: str,
        user_id: str,
        channel: str = "_global",
    ) -> dict[str, Any] | None:
        """
        Look up an existing entity by name or alias, scoped to (user_id, channel).

        Tries in order:
          1. Exact case-insensitive name match.
          2. Case-insensitive alias match.
          3. Slug match (lowercased, alphanumerics only — `entity_slug`) against
             name or aliases.

        Searches the given channel plus '_global'. Returns the most-salient match,
        or None if nothing matches.
        """
        if not name or not name.strip():
            return None

        needle = name.strip()
        needle_lower = needle.lower()
        needle_slug = entity_slug(needle)

        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (e:Entity)
                WHERE e.user_id = $user_id
                  AND (e.channel = $channel OR e.channel = '_global')
                  AND (
                    toLower(e.name) = $needle_lower
                    OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) = $needle_lower)
                    OR (
                      $needle_slug <> ''
                      AND (
                        // apoc strip matches entity_slug() (alnum-only); the old
                        // space-only replace() never matched hyphenated names.
                        apoc.text.replace(toLower(e.name), '[^a-z0-9]', '') = $needle_slug
                        OR any(a IN coalesce(e.aliases, [])
                               WHERE apoc.text.replace(toLower(a), '[^a-z0-9]', '') = $needle_slug)
                      )
                    )
                  )
                RETURN e.id AS id,
                       e.name AS name,
                       e.type AS type,
                       e.aliases AS aliases,
                       e.description AS description,
                       e.channel AS channel,
                       coalesce(e.salience, 0.5) AS salience
                ORDER BY
                    CASE WHEN toLower(e.name) = $needle_lower THEN 0 ELSE 1 END,
                    coalesce(e.salience, 0.5) DESC,
                    e.last_accessed DESC
                LIMIT 1
            """,
                user_id=user_id,
                channel=channel,
                needle_lower=needle_lower,
                needle_slug=needle_slug,
            )
            record = result.single()
            if not record:
                return None
            return dict(record)

    def entity_name_rows(self, user_id: str, channel: str) -> list[dict[str, Any]]:
        """Every entity in `channel` plus ``_global`` for one user, as ``id``, ``name``,
        ``aliases`` and ``salience``, least salient first.

        The bulk counterpart of :meth:`find_entity_by_name_or_alias`: the entity-link
        backfill builds one name index per (user, channel) from these rows, and the
        ascending order lets a more salient entity overwrite a less salient one that
        shares a name.
        """
        with Neo4jConnection.session() as session:
            rows = session.run("""
        MATCH (e:Entity)
        WHERE e.user_id = $user_id
          AND (e.channel = $channel OR e.channel = '_global')
        RETURN e.id AS id, e.name AS name,
               coalesce(e.aliases, []) AS aliases,
               coalesce(e.salience, 0.5) AS salience
        ORDER BY coalesce(e.salience, 0.5) ASC
    """, user_id=user_id, channel=channel)
            return [dict(r) for r in rows]

    def merge_entity_aliases(
        self,
        entity_id: str,
        user_id: str,
        aliases: list[str] | None = None,
        description: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> bool:
        """
        Idempotently fold new aliases (case-insensitive dedup against existing),
        coalesce-fill description (never overwrite a populated value), and
        merge properties (per-key coalesce, JSON-encoded).

        Returns True if the entity exists, False otherwise.
        """
        clean_aliases = [a.strip() for a in (aliases or []) if a and a.strip()]
        properties_json = json.dumps(properties) if properties else None

        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (e:Entity {id: $entity_id})
                WHERE e.user_id = $user_id
                WITH e,
                     [a IN $aliases
                      WHERE NOT toLower(a) IN [x IN coalesce(e.aliases, []) | toLower(x)]
                        AND toLower(a) <> toLower(e.name)
                     ] AS new_aliases
                SET e.aliases = coalesce(e.aliases, []) + new_aliases,
                    e.description = coalesce(e.description, $description),
                    e.properties = CASE
                        WHEN e.properties IS NULL THEN $properties
                        ELSE e.properties
                    END,
                    e.last_accessed = datetime(),
                    e.access_count = coalesce(e.access_count, 0) + 1
                RETURN e.id AS id
            """,
                entity_id=entity_id,
                user_id=user_id,
                aliases=clean_aliases,
                description=description,
                properties=properties_json,
            )
            return result.single() is not None

    def store_fact(self, fact: Fact, user_id: str | None = None, channel: str = "_global") -> None:
        """
        Store a fact and link to entities.

        Args:
            fact: Fact object to store
            user_id: User ID for linking
            channel: Memory channel
        """
        with Neo4jConnection.session() as session:
            session.run("""
                CREATE (f:Fact {
                    id: $id,
                    claim: $claim,
                    claim_hash: $claim_hash,
                    confidence: $confidence,
                    source: $source,
                    source_turn_id: $source_turn_id,
                    embedding: $embedding,
                    user_id: $user_id,
                    channel: $channel,
                    created_at: datetime(),
                    last_accessed: datetime(),
                    access_count: 0,
                    salience: $salience,
                    temporal_context: $temporal_context
                })

                // Link to user
                WITH f
                MERGE (u:User {id: $user_id})
                MERGE (u)-[:HAS_FACT]->(f)

                // Link to source turn if provided
                WITH f
                OPTIONAL MATCH (t:Turn {id: $source_turn_id})
                FOREACH (_ IN CASE WHEN t IS NOT NULL THEN [1] ELSE [] END |
                    MERGE (f)-[:DERIVED_FROM]->(t)
                )

                // Link to entities
                WITH f
                UNWIND $entity_ids AS entity_id
                MATCH (e:Entity {id: entity_id})
                MERGE (f)-[:ABOUT]->(e)
            """,
                id=fact.id,
                claim=fact.claim,
                claim_hash=fact.claim_hash,
                confidence=fact.confidence,
                source=fact.source,
                source_turn_id=fact.source_turn_id,
                embedding=fact.embedding,
                entity_ids=fact.entity_ids,
                user_id=user_id,
                channel=channel,
                salience=fact.salience,
                temporal_context=fact.temporal_context
            ).consume()  # Ensure transaction commits

    def supersede_fact(
        self,
        original_fact_id: str,
        new_fact: Fact,
        user_id: str,
        channel: str = "_global",
        reason: str = "user_correction",
    ) -> Fact | None:
        """
        Mark an existing fact as superseded and create a new corrected version.

        Creates a SUPERSEDES relationship between the new and old fact.
        The original fact's confidence is reduced to 0.1 (effectively deprecated).

        Args:
            original_fact_id: ID of the fact being superseded
            new_fact: The new corrected fact to store
            user_id: User ID for linking
            channel: Memory channel
            reason: Reason for supersession (e.g., 'user_correction', 'contradiction')

        Returns:
            The new fact if successful, None if original not found
        """

        with Neo4jConnection.session() as session:
            # First check if original fact exists
            check_result = session.run("""
                MATCH (f:Fact {id: $original_id, user_id: $user_id})
                RETURN f.id AS id
            """,
                original_id=original_fact_id,
                user_id=user_id
            )

            if not check_result.single():
                logger.warning(f"Cannot supersede: fact {original_fact_id} not found")
                return None

            # Create new fact and supersede old one in a single transaction
            session.run("""
                // Find and update the original fact
                MATCH (old:Fact {id: $original_id, user_id: $user_id})
                SET old.superseded_at = datetime(),
                    old.superseded_by_id = $new_id,
                    old.confidence = 0.1

                // Create the new fact
                CREATE (new:Fact {
                    id: $new_id,
                    claim: $claim,
                    claim_hash: $claim_hash,
                    confidence: $confidence,
                    source: $source,
                    source_turn_id: $source_turn_id,
                    embedding: $embedding,
                    user_id: $user_id,
                    channel: $channel,
                    created_at: datetime(),
                    supersedes_id: $original_id
                })

                // Create supersession relationship
                CREATE (new)-[:SUPERSEDES {reason: $reason, at: datetime()}]->(old)

                // Link new fact to user
                WITH new
                MERGE (u:User {id: $user_id})
                MERGE (u)-[:HAS_FACT]->(new)

                // Copy entity links from old fact to new
                WITH new
                MATCH (old:Fact {id: $original_id})-[:ABOUT]->(e:Entity)
                MERGE (new)-[:ABOUT]->(e)
            """,
                original_id=original_fact_id,
                new_id=new_fact.id,
                claim=new_fact.claim,
                claim_hash=new_fact.claim_hash,
                confidence=new_fact.confidence,
                source=new_fact.source,
                source_turn_id=new_fact.source_turn_id,
                embedding=new_fact.embedding,
                user_id=user_id,
                channel=channel,
                reason=reason
            ).consume()

            logger.info(
                f"Superseded fact {original_fact_id} with {new_fact.id} "
                f"(reason: {reason})"
            )

            # Log to audit if available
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
                    }
                )

            return new_fact

    def get_fact_by_id(
        self,
        fact_id: str,
        user_id: str,
    ) -> dict[str, Any] | None:
        """Get a single fact by ID, scoped to user_id."""
        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (f:Fact {id: $fact_id})
                WHERE f.user_id = $user_id
                OPTIONAL MATCH (f)-[:ABOUT]->(e:Entity)
                WITH f, collect(e.id) AS entity_ids
                RETURN f.id AS id,
                       f.claim AS claim,
                       f.claim_hash AS claim_hash,
                       f.confidence AS confidence,
                       f.source AS source,
                       f.source_turn_id AS source_turn_id,
                       f.channel AS channel,
                       f.created_at AS created_at,
                       f.last_accessed AS last_accessed,
                       f.access_count AS access_count,
                       f.salience AS salience,
                       f.temporal_context AS temporal_context,
                       f.superseded_at AS superseded_at,
                       f.superseded_by_id AS superseded_by_id,
                       f.forgotten_at AS forgotten_at,
                       f.flagged_for_review AS flagged_for_review,
                       entity_ids
            """, fact_id=fact_id, user_id=user_id)

            record = result.single()
            if not record:
                return None
            # Every time as an ISO string: this dict goes out as JSON, and the
            # times of superseding and forgetting are not among the usual fields.
            return convert_all_datetimes(dict(record))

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
        """
        Update editable fields on a fact in place.

        Caller is responsible for providing a fresh `embedding` and `claim_hash`
        when `claim` changes — re-embedding is owned by the AgentMemory interface.

        Returns the updated fact dict, or None if not found.
        """
        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (f:Fact {id: $fact_id})
                WHERE f.user_id = $user_id
                SET f.claim = coalesce($claim, f.claim),
                    f.claim_hash = coalesce($claim_hash, f.claim_hash),
                    f.embedding = coalesce($embedding, f.embedding),
                    f.confidence = coalesce($confidence, f.confidence),
                    f.source = coalesce($source, f.source),
                    f.temporal_context = coalesce($temporal_context, f.temporal_context),
                    f.salience = coalesce($salience, f.salience)
                RETURN f.id AS id
            """,
                fact_id=fact_id,
                user_id=user_id,
                claim=claim,
                claim_hash=claim_hash,
                embedding=embedding,
                confidence=confidence,
                source=source,
                temporal_context=temporal_context,
                salience=salience,
            )
            record = result.single()
            if not record:
                return None

        if self._audit_logger:
            self._audit_logger.log_write(
                operation="update",
                memory_type="semantic",
                user_id=user_id,
                channel=channel,
                record_ids=[fact_id],
                metadata={
                    "entity_kind": "fact",
                    "fields_updated": [
                        k for k, v in {
                            "claim": claim,
                            "confidence": confidence,
                            "source": source,
                            "temporal_context": temporal_context,
                            "salience": salience,
                        }.items() if v is not None
                    ],
                },
            )

        return self.get_fact_by_id(fact_id, user_id)

    def forget_fact(
        self,
        fact_id: str,
        user_id: str,
        channel: str = "_global",
    ) -> dict[str, Any] | None:
        """Retire a fact from recall and keep it on record ("forget this").

        On the graph a forgotten fact is one marked as about the past, with its
        salience at 0.05 and its confidence cut to three tenths (never below
        0.05): the searches test for the first two. The time is stamped as well
        (``forgotten_at``), which on the PostgreSQL twin is the whole of the
        state. Forgetting a fact a second time changes nothing.

        Returns the fact, or None when the user has none by that id.
        """
        current = self.get_fact_by_id(fact_id, user_id)
        if current is None:
            return None
        if current.get("forgotten_at"):
            return current
        lowered = max(0.05, round(float(current.get("confidence") or 0.5) * 0.3, 3))
        with Neo4jConnection.session() as session:
            session.run("""
                MATCH (f:Fact {id: $fact_id})
                WHERE f.user_id = $user_id
                SET f.confidence = $confidence,
                    f.temporal_context = $temporal_context,
                    f.salience = $salience,
                    f.forgotten_at = datetime()
            """,
                fact_id=fact_id,
                user_id=user_id,
                confidence=lowered,
                temporal_context="past",
                salience=0.05,
            ).consume()

        if self._audit_logger:
            self._audit_logger.log_write(
                operation="update",
                memory_type="semantic",
                user_id=user_id,
                channel=channel,
                record_ids=[fact_id],
                metadata={
                    "entity_kind": "fact",
                    "fields_updated": ["confidence", "temporal_context", "salience", "forgotten_at"],
                },
            )
        return self.get_fact_by_id(fact_id, user_id)

    def delete_fact(
        self,
        fact_id: str,
        user_id: str,
        channel: str = "_global",
    ) -> bool:
        """
        Delete a fact and all its relationships.

        Returns True if a fact was deleted, False if not found.
        """
        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (f:Fact {id: $fact_id})
                WHERE f.user_id = $user_id
                WITH f, f.id AS deleted_id
                DETACH DELETE f
                RETURN deleted_id
            """, fact_id=fact_id, user_id=user_id)
            record = result.single()
            deleted = record is not None and record["deleted_id"] is not None

        if deleted and self._audit_logger:
            self._audit_logger.log_write(
                operation="delete",
                memory_type="semantic",
                user_id=user_id,
                channel=channel,
                record_ids=[fact_id],
                metadata={"entity_kind": "fact"},
            )

        return deleted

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
        """
        Update editable fields on an entity in place.

        `properties` replaces (not merges) — the explorer is the source of truth.
        Caller is responsible for providing a fresh `embedding` when `name` or
        `description` changes.

        Returns the updated entity dict, or None if not found.
        """
        validated_type = self._validate_entity_type(type) if type is not None else None
        properties_json = json.dumps(properties) if properties is not None else None

        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (e:Entity {id: $entity_id})
                WHERE e.user_id = $user_id
                SET e.name = coalesce($name, e.name),
                    e.type = coalesce($type, e.type),
                    e.description = coalesce($description, e.description),
                    e.aliases = coalesce($aliases, e.aliases),
                    e.properties = coalesce($properties, e.properties),
                    e.embedding = coalesce($embedding, e.embedding)
                RETURN e.id AS id
            """,
                entity_id=entity_id,
                user_id=user_id,
                name=name,
                type=validated_type,
                description=description,
                aliases=aliases,
                properties=properties_json,
                embedding=embedding,
            )
            record = result.single()
            if not record:
                return None

        if self._audit_logger:
            self._audit_logger.log_write(
                operation="update",
                memory_type="semantic",
                user_id=user_id,
                channel=channel,
                record_ids=[entity_id],
                metadata={
                    "entity_kind": "entity",
                    "fields_updated": [
                        k for k, v in {
                            "name": name,
                            "type": type,
                            "description": description,
                            "aliases": aliases,
                            "properties": properties,
                        }.items() if v is not None
                    ],
                },
            )

        return self.get_entity_by_id(entity_id, user_id)

    def delete_entity(
        self,
        entity_id: str,
        user_id: str,
        channel: str = "_global",
    ) -> bool:
        """
        Delete an entity and all relationships (including ABOUT edges from facts).

        Returns True if an entity was deleted, False if not found.
        """
        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (e:Entity {id: $entity_id})
                WHERE e.user_id = $user_id
                WITH e, e.id AS deleted_id
                DETACH DELETE e
                RETURN deleted_id
            """, entity_id=entity_id, user_id=user_id)
            record = result.single()
            deleted = record is not None and record["deleted_id"] is not None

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

    def vector_search_facts(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        min_confidence: float = 0.5,
        user_id: str | None = None,
        channel: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Search facts by vector similarity.

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            min_confidence: Minimum confidence threshold
            user_id: Filter by user ID
            channel: Filter by channel (searches channel + _global)

        Returns:
            List of matching facts
        """
        with Neo4jConnection.session() as session:
            # Build filters using utility
            filters = CypherFilterBuilder("f")
            filters.add_user_filter(user_id).add_channel_filter(channel)

            result = session.run(cast(LiteralString, f"""
                CALL db.index.vector.queryNodes('fact_embeddings', $k, $embedding)
                YIELD node AS f, score
                WHERE f.confidence >= $min_confidence
                  AND f.superseded_at IS NULL
                  // Exclude forgotten/retired facts (forget_fact stamps
                  // temporal_context='past' + salience≈0.05); a genuinely-past
                  // but still-valid fact keeps normal salience and is kept.
                  AND NOT (coalesce(f.temporal_context, 'current') = 'past'
                           AND coalesce(f.salience, 0.5) < 0.1)
                  {filters.build_inline()}

                // Update access stats (like Entity does)
                SET f.last_accessed = datetime(),
                    f.access_count = coalesce(f.access_count, 0) + 1

                WITH f, score
                OPTIONAL MATCH (f)-[:ABOUT]->(e:Entity)
                RETURN f.id AS id,
                       f.claim AS claim,
                       f.confidence AS confidence,
                       f.source AS source,
                       f.channel AS channel,
                       coalesce(f.salience, 0.5) AS salience,
                       f.temporal_context AS temporal_context,
                       collect(e.name) AS entities,
                       score
                ORDER BY score DESC
            """),
                k=top_k * 2,  # Over-fetch for filtering
                embedding=query_embedding,
                min_confidence=min_confidence,
                user_id=user_id,
                channel=channel
            )

            return [dict(record) for record in result][:top_k]

    def vector_search_entities(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        user_id: str | None = None,
        channel: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Search entities by vector similarity.

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            user_id: Filter by user ID
            channel: Filter by channel (searches channel + _global)

        Returns:
            List of matching entities
        """
        with Neo4jConnection.session() as session:
            # Build filters using utility
            filters = CypherFilterBuilder("e")
            filters.add_user_filter(user_id).add_channel_filter(channel)

            result = session.run(cast(LiteralString, f"""
                CALL db.index.vector.queryNodes('entity_embeddings', $k, $embedding)
                YIELD node AS e, score
                WHERE true {filters.build_inline()}

                // Update access stats
                SET e.last_accessed = datetime(),
                    e.access_count = e.access_count + 1

                RETURN e.id AS id,
                       e.name AS name,
                       e.type AS type,
                       e.description AS description,
                       e.salience AS salience,
                       e.channel AS channel,
                       score
                ORDER BY score DESC
            """),
                k=top_k * 2,  # Over-fetch for filtering
                embedding=query_embedding,
                user_id=user_id,
                channel=channel
            )

            return [dict(record) for record in result][:top_k]

    def get_entity_graph(
        self,
        entity_ids: list[str],
        depth: int = 2,
        user_id: str | None = None,
        channel: str | None = None,
        max_related: int = 50
    ) -> dict[str, Any]:
        """
        Traverse entity relationships to get context.

        Args:
            entity_ids: List of entity IDs to start from
            depth: Relationship traversal depth (capped at 3)
            user_id: Filter by user ID
            channel: Filter by channel (searches channel + _global)
            max_related: Maximum number of related entities to return (default 50)

        Returns:
            Dictionary with entities, related entities, and facts
        """
        # Validate depth to prevent expensive traversals
        validated_depth = max(1, min(int(depth), 3))
        validated_max_related = max(1, min(int(max_related), 100))

        with Neo4jConnection.session() as session:
            # Build filters using utilities for each node alias
            entity_filters = CypherFilterBuilder("e")
            entity_filters.add_user_filter(user_id).add_channel_filter(channel)

            related_filters = CypherFilterBuilder("related")
            related_filters.add_channel_filter(channel)

            fact_filters = CypherFilterBuilder("f")
            fact_filters.add_channel_filter(channel)

            result = session.run(cast(LiteralString, f"""
                UNWIND $entity_ids AS eid
                MATCH (e:Entity {{id: eid}})
                WHERE true {entity_filters.build_inline()}

                // Get related entities within depth, filtered by channel
                // Use validated_depth directly in query (it's an integer, safe)
                OPTIONAL MATCH path = (e)-[r*1..{validated_depth}]-(related:Entity)
                WHERE true {related_filters.build_inline()}

                // Get facts about these entities, filtered by channel
                OPTIONAL MATCH (f:Fact)-[:ABOUT]->(e)
                WHERE true {fact_filters.build_inline()}

                // Collect results with limits to prevent memory issues
                WITH e,
                     collect(DISTINCT {{
                         entity: related,
                         relationship: type(last(relationships(path))),
                         path_length: length(path)
                     }})[0..$max_related] AS related_limited,
                     collect(DISTINCT f)[0..50] AS facts_limited

                RETURN e AS entity,
                       related_limited AS related,
                       facts_limited AS facts
            """),
                entity_ids=entity_ids,
                max_related=validated_max_related,
                user_id=user_id,
                channel=channel
            )

            entities = []
            all_related = []
            all_facts = []

            for record in result:
                if record["entity"]:
                    entities.append(dict(record["entity"]))
                # Convert the related entity Node to a plain dict — downstream
                # scoring (`entity["final_score"] = …`) mutates these, and a raw
                # neo4j Node rejects item assignment ('Node' object does not
                # support item assignment), which silently breaks recall.
                for r in record["related"]:
                    if r.get("entity"):
                        all_related.append({
                            "entity": dict(r["entity"]),
                            "relationship": r.get("relationship"),
                            "path_length": r.get("path_length"),
                        })
                all_facts.extend([dict(f) for f in record["facts"] if f])

            return {
                "entities": entities,
                "related": all_related,
                "facts": all_facts
            }

    def create_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        properties: dict[str, Any] | None = None,
        user_id: str | None = None,
        channel: str = "_global"
    ) -> None:
        """
        Create a relationship between entities.

        Args:
            source_id: Source entity ID
            target_id: Target entity ID
            rel_type: Relationship type
            properties: Optional relationship properties
            user_id: User ID (for validation)
            channel: Channel for the relationship
        """
        with Neo4jConnection.session() as session:
            props = properties or {}

            # Build user filter for security
            user_filter = ""
            if user_id:
                user_filter = "AND s.user_id = $user_id AND t.user_id = $user_id"

            session.run(cast(LiteralString, f"""
                MATCH (s:Entity {{id: $source_id}})
                MATCH (t:Entity {{id: $target_id}})
                WHERE true {user_filter}
                MERGE (s)-[r:{rel_type}]->(t)
                SET r += $properties,
                    r.channel = $channel,
                    r.created_at = datetime()
            """),
                source_id=source_id,
                target_id=target_id,
                properties=props,
                user_id=user_id,
                channel=channel
            )

    def _fact_entities(self, session, fact_id: str, user_id: str) -> list[dict[str, Any]]:
        """Return the {id,name,type} entities a fact is ABOUT (shared by link/unlink)."""
        result = session.run(
            """
            MATCH (f:Fact {id: $fact_id})
            WHERE f.user_id = $user_id
            OPTIONAL MATCH (f)-[:ABOUT]->(e:Entity)
            WITH [x IN collect(e) WHERE x IS NOT NULL | {id: x.id, name: x.name, type: x.type}] AS entities
            RETURN entities
            """,
            fact_id=fact_id,
            user_id=user_id,
        )
        record = result.single()
        return record["entities"] if record else []

    def link_fact_to_entity(
        self, fact_id: str, entity_id: str, user_id: str
    ) -> list[dict[str, Any]] | None:
        """
        Create a manual (f:Fact)-[:ABOUT]->(e:Entity) link (#905).

        User-scoped on both nodes so links never cross users. Returns the fact's
        full {id,name,type} entity list after linking, or None if either node is
        missing for this user.
        """
        with Neo4jConnection.session() as session:
            result = session.run(
                """
                MATCH (f:Fact {id: $fact_id})
                WHERE f.user_id = $user_id
                MATCH (e:Entity {id: $entity_id})
                WHERE e.user_id = $user_id
                MERGE (f)-[r:ABOUT]->(e)
                ON CREATE SET r.method = 'manual', r.created_at = datetime()
                RETURN f.id AS fid
                """,
                fact_id=fact_id,
                entity_id=entity_id,
                user_id=user_id,
            )
            if result.single() is None:
                return None
            return self._fact_entities(session, fact_id, user_id)

    def unlink_fact_from_entity(
        self, fact_id: str, entity_id: str, user_id: str
    ) -> list[dict[str, Any]] | None:
        """
        Remove a (f:Fact)-[:ABOUT]->(e:Entity) link (#905). User-scoped.

        Returns the fact's remaining entity list, or None if the fact is missing
        for this user.
        """
        with Neo4jConnection.session() as session:
            exists = session.run(
                "MATCH (f:Fact {id: $fact_id}) WHERE f.user_id = $user_id RETURN f.id AS fid",
                fact_id=fact_id,
                user_id=user_id,
            ).single()
            if exists is None:
                return None
            session.run(
                """
                MATCH (f:Fact {id: $fact_id})-[r:ABOUT]->(e:Entity {id: $entity_id})
                WHERE f.user_id = $user_id AND e.user_id = $user_id
                DELETE r
                """,
                fact_id=fact_id,
                entity_id=entity_id,
                user_id=user_id,
            )
            return self._fact_entities(session, fact_id, user_id)

    def list_entities(
        self,
        user_id: str,
        channel: str = "_global",
        offset: int = 0,
        limit: int = 20,
        search: str | None = None,
        entity_type: str | None = None
    ) -> tuple[list[dict[str, Any]], int]:
        """
        List entities with pagination and optional filtering.

        Args:
            user_id: User ID to filter by
            channel: Filter by channel (searches channel + _global)
            offset: Number of records to skip
            limit: Maximum number of records to return
            search: Optional text search on entity name
            entity_type: Optional filter by entity type

        Returns:
            Tuple of (entities list, total count)
        """
        with Neo4jConnection.session() as session:
            # Build WHERE conditions
            conditions = ["e.user_id = $user_id"]

            # Channel filter - _all means no filter, otherwise search both specified channel and _global
            if channel == "_all":
                pass  # No channel filter - show all channels
            elif channel and channel != "_global":
                conditions.append("(e.channel = $channel OR e.channel = '_global')")
            else:
                conditions.append("e.channel = '_global'")

            # Text search on name
            if search:
                conditions.append("toLower(e.name) CONTAINS toLower($search)")

            # Filter by entity type
            if entity_type:
                conditions.append("e.type = $entity_type")

            where_clause = " AND ".join(conditions)

            # Get total count
            count_result = session.run(cast(LiteralString, f"""
                MATCH (e:Entity)
                WHERE {where_clause}
                RETURN count(e) AS total
            """),
                user_id=user_id,
                channel=channel,
                search=search,
                entity_type=entity_type
            )
            count_record = count_result.single()
            total = count_record["total"] if count_record else 0

            # Get paginated results
            result = session.run(cast(LiteralString, f"""
                MATCH (e:Entity)
                WHERE {where_clause}
                RETURN e.id AS id,
                       e.name AS name,
                       e.type AS type,
                       e.channel AS channel,
                       e.salience AS salience,
                       e.description AS description,
                       e.last_accessed AS last_accessed,
                       e.access_count AS access_count,
                       e.first_seen AS first_seen
                ORDER BY e.salience DESC, e.last_accessed DESC
                SKIP $offset
                LIMIT $limit
            """),
                user_id=user_id,
                channel=channel,
                search=search,
                entity_type=entity_type,
                offset=offset,
                limit=limit
            )

            entities = []
            for record in result:
                entity = convert_record_datetimes(dict(record))
                entities.append(entity)
            return entities, total

    def list_facts(
        self,
        user_id: str,
        channel: str = "_global",
        offset: int = 0,
        limit: int = 20,
        min_confidence: float = 0.0,
        search: str | None = None
    ) -> tuple[list[dict[str, Any]], int]:
        """
        List facts with pagination and optional filtering.

        Args:
            user_id: User ID to filter by
            channel: Filter by channel (searches channel + _global)
            offset: Number of records to skip
            limit: Maximum number of records to return
            min_confidence: Minimum confidence threshold (0.0 to 1.0)
            search: Optional text search on fact claim

        Returns:
            Tuple of (facts list, total count)
        """
        with Neo4jConnection.session() as session:
            # Build WHERE conditions
            conditions = ["f.user_id = $user_id", "f.confidence >= $min_confidence"]

            # Channel filter - _all means no filter, otherwise search both specified channel and _global
            if channel == "_all":
                pass  # No channel filter - show all channels
            elif channel and channel != "_global":
                conditions.append("(f.channel = $channel OR f.channel = '_global')")
            else:
                conditions.append("f.channel = '_global'")

            # Text search on claim
            if search:
                conditions.append("toLower(f.claim) CONTAINS toLower($search)")

            where_clause = " AND ".join(conditions)

            # Get total count
            count_result = session.run(cast(LiteralString, f"""
                MATCH (f:Fact)
                WHERE {where_clause}
                RETURN count(f) AS total
            """),
                user_id=user_id,
                channel=channel,
                min_confidence=min_confidence,
                search=search
            )
            count_record = count_result.single()
            total = count_record["total"] if count_record else 0

            # Get paginated results with the ABOUT'd entities. Project both the
            # id list (back-compat: `entity_ids` is part of the MemoryFact
            # contract) and richer `{id,name,type}` objects so the client can
            # render a clickable "Mentioned entities" section (#538).
            result = session.run(cast(LiteralString, f"""
                MATCH (f:Fact)
                WHERE {where_clause}
                OPTIONAL MATCH (f)-[:ABOUT]->(e:Entity)
                WITH f, collect(e) AS es
                WITH f,
                     [x IN es WHERE x IS NOT NULL | x.id] AS entity_ids,
                     [x IN es WHERE x IS NOT NULL | {{id: x.id, name: x.name, type: x.type}}] AS entities
                RETURN f.id AS id,
                       f.claim AS claim,
                       f.confidence AS confidence,
                       f.source AS source,
                       f.channel AS channel,
                       f.source_turn_id AS source_turn_id,
                       f.created_at AS created_at,
                       f.promoted_from AS promoted_from,
                       entity_ids,
                       entities
                ORDER BY f.confidence DESC, f.created_at DESC
                SKIP $offset
                LIMIT $limit
            """),
                user_id=user_id,
                channel=channel,
                min_confidence=min_confidence,
                search=search,
                offset=offset,
                limit=limit
            )

            facts = []
            for record in result:
                fact = convert_record_datetimes(dict(record))
                facts.append(fact)
            return facts, total

    def keyword_search_facts(
        self,
        keywords: str,
        user_id: str,
        channels: list[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        """The user's live facts in ``channels`` that hold any of the space-separated
        ``keywords``, best match first: the keyword arm of hybrid recall.

        On the graph this is the ``fact_search`` full-text index, ranked by its BM25
        score over every user's facts. Superseded and forgotten facts are left out.
        """
        with Neo4jConnection.session() as session:
            result = session.run("""
        CALL db.index.fulltext.queryNodes('fact_search', $keywords)
        YIELD node AS f, score
        WHERE f.user_id = $user_id
          AND f.channel IN $channels
          AND f.superseded_at IS NULL
          // Exclude forgotten/retired facts (forget_fact: past + salience≈0.05).
          AND NOT (coalesce(f.temporal_context, 'current') = 'past'
                   AND coalesce(f.salience, 0.5) < 0.1)
        RETURN f.id AS id,
               f.claim AS claim,
               f.confidence AS confidence,
               f.source AS source,
               f.channel AS channel,
               f.salience AS salience,
               f.temporal_context AS temporal_context,
               score
        ORDER BY score DESC
        LIMIT $limit
        """,
                keywords=_escape_lucene(keywords),
                user_id=user_id,
                channels=channels,
                limit=limit,
            )
            return [dict(r) for r in result]

    def get_facts_about_entities(
        self,
        entity_ids: list[str],
        user_id: str,
        channels: list[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        """The user's live facts in ``channels`` that are about any of the entities,
        most confident first, each with the names of those entities it is about
        (``linked_entities``): the second step of entity-centric recall.
        ``entity_ids`` are in order of preference, best first: among facts of equal
        confidence and salience, a fact about an earlier entity comes first, so
        ``limit`` cuts the facts of the later ones."""
        with Neo4jConnection.session() as session:
            result = session.run("""
        MATCH (f:Fact)-[:ABOUT]->(e:Entity)
        WHERE e.id IN $entity_ids
          AND f.user_id = $user_id
          AND f.channel IN $channels
          AND f.superseded_at IS NULL
          // Exclude forgotten/retired facts (forget_fact: past + salience≈0.05).
          AND NOT (coalesce(f.temporal_context, 'current') = 'past'
                   AND coalesce(f.salience, 0.5) < 0.1)
        WITH f, collect(e.name) AS linked_entities,
             min([i IN range(0, size($entity_ids) - 1) WHERE $entity_ids[i] = e.id][0]) AS entity_rank
        RETURN f.id AS id,
               f.claim AS claim,
               f.confidence AS confidence,
               f.source AS source,
               f.channel AS channel,
               f.salience AS salience,
               f.temporal_context AS temporal_context,
               linked_entities
        ORDER BY f.confidence DESC, f.salience DESC, entity_rank, f.id
        LIMIT $limit
        """,
                entity_ids=entity_ids,
                user_id=user_id,
                channels=channels,
                limit=limit,
            )
            return [dict(r) for r in result]

    def get_salient_facts(
        self,
        channels: list[str],
        *,
        limit: int = 8,
        min_salience: float = 0.6,
        min_confidence: float = 0.0,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """The stable high-salience core: top facts by salience across ``channels``.

        Non-vector and *maintained, not searched* (mirrors
        :meth:`ProceduralMemory.get_reflex_procedures`) — injected every turn as a
        stable block, independent of the current query. Excludes superseded facts
        (``superseded_at``) and retired/forgotten ones (``forget`` drops salience to
        0.05 and flips ``temporal_context`` to ``past``), so only durable, current,
        high-value knowledge surfaces.

        ``user_id`` is not used on the graph, where the channels alone select the
        facts (promoted ``_global`` facts there have no owner to match); the
        PostgreSQL twin requires it.
        """
        if not channels:
            return []
        with Neo4jConnection.session() as session:
            result = session.run(
                """
                MATCH (f:Fact)
                WHERE f.channel IN $channels
                  AND f.superseded_at IS NULL
                  AND coalesce(f.temporal_context, 'current') <> 'past'
                  AND coalesce(f.salience, 0.5) >= $min_salience
                  AND coalesce(f.confidence, 0.0) >= $min_confidence
                RETURN f.id AS id,
                       f.claim AS claim,
                       f.confidence AS confidence,
                       f.channel AS channel,
                       coalesce(f.salience, 0.5) AS salience,
                       f.temporal_context AS temporal_context
                ORDER BY salience DESC, f.confidence DESC
                LIMIT $limit
            """,
                channels=channels,
                limit=limit,
                min_salience=min_salience,
                min_confidence=min_confidence,
            )
            return [convert_record_datetimes(dict(record)) for record in result]

    def get_salient_entities(
        self,
        channels: list[str],
        *,
        limit: int = 8,
        min_salience: float = 0.6,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Companion to :meth:`get_salient_facts` — top entities by salience.

        Same maintained-not-searched contract; surfaces the durable entities the
        agent should always keep in view alongside the salient facts. ``user_id``
        is not used on the graph, as there; the PostgreSQL twin requires it.
        """
        if not channels:
            return []
        with Neo4jConnection.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE e.channel IN $channels
                  AND coalesce(e.salience, 0.5) >= $min_salience
                RETURN e.id AS id,
                       e.name AS name,
                       e.type AS type,
                       e.channel AS channel,
                       coalesce(e.salience, 0.5) AS salience,
                       e.description AS description
                ORDER BY salience DESC, e.last_accessed DESC
                LIMIT $limit
            """,
                channels=channels,
                limit=limit,
                min_salience=min_salience,
            )
            return [convert_record_datetimes(dict(record)) for record in result]

    def get_entity_by_id(
        self,
        entity_id: str,
        user_id: str
    ) -> dict[str, Any] | None:
        """
        Get a single entity by ID.

        Args:
            entity_id: Entity ID to retrieve
            user_id: User ID for access control

        Returns:
            Entity dict or None if not found
        """
        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (e:Entity {id: $entity_id})
                WHERE e.user_id = $user_id
                RETURN e.id AS id,
                       e.name AS name,
                       e.type AS type,
                       e.channel AS channel,
                       e.salience AS salience,
                       e.description AS description,
                       e.aliases AS aliases,
                       e.last_accessed AS last_accessed,
                       e.access_count AS access_count,
                       e.first_seen AS first_seen
            """,
                entity_id=entity_id,
                user_id=user_id
            )

            record = result.single()
            if not record:
                return None

            return convert_record_datetimes(dict(record))

    def get_entity_facts_and_relationships(
        self,
        entity_id: str,
        user_id: str,
        depth: int = 2
    ) -> dict[str, Any]:
        """
        Get an entity with its connected facts and relationships.

        Args:
            entity_id: Entity ID to retrieve
            user_id: User ID for access control
            depth: Relationship traversal depth (capped at 3)

        Returns:
            Dictionary with entity, facts, and relationships
        """
        # Note: depth parameter reserved for future use
        _ = max(1, min(int(depth), 3))

        with Neo4jConnection.session() as session:
            # Get entity
            entity = self.get_entity_by_id(entity_id, user_id)
            if not entity:
                return {"entity": None, "facts": [], "relationships": []}

            # Get facts about this entity
            facts_result = session.run("""
                MATCH (f:Fact)-[:ABOUT]->(e:Entity {id: $entity_id})
                WHERE f.user_id = $user_id
                RETURN f.id AS id,
                       f.claim AS claim,
                       f.confidence AS confidence,
                       f.source AS source,
                       f.channel AS channel,
                       f.promoted_from AS promoted_from
                ORDER BY f.confidence DESC
                LIMIT 50
            """,
                entity_id=entity_id,
                user_id=user_id
            )
            facts = [dict(record) for record in facts_result]

            # Get relationships to other entities. Consolidation stores edges as
            # (:Entity)-[:RELATES_TO {type}]->(:Entity), carrying the *semantic*
            # label in the `type` property — so prefer it over the generic Neo4j
            # rel type (which is always "RELATES_TO"); falls back for legacy edges (#542).
            rel_result = session.run("""
                MATCH (e:Entity {id: $entity_id})-[r]->(target:Entity)
                WHERE e.user_id = $user_id AND target.user_id = $user_id
                RETURN coalesce(r.type, type(r)) AS type,
                       target.id AS target_id,
                       target.name AS target_name,
                       target.type AS target_type
                LIMIT 50
            """,
                entity_id=entity_id,
                user_id=user_id
            )
            relationships = [
                {
                    "type": record["type"],
                    "target": {
                        "id": record["target_id"],
                        "name": record["target_name"],
                        "type": record["target_type"]
                    }
                }
                for record in rel_result
            ]

            return {
                "entity": entity,
                "facts": facts,
                "relationships": relationships
            }
