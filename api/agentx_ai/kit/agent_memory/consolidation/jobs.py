"""Background consolidation jobs for memory processing."""

from dataclasses import dataclass, field
from datetime import datetime, UTC
from typing import Any, NamedTuple, TYPE_CHECKING, cast
from collections.abc import Awaitable, Callable, Sequence
from uuid import uuid4
import logging
import json
import queue
import re
import time

from ..connections import get_postgres_session, RedisConnection
from ..embedding_queue import _is_transient
from ..embeddings import get_embedder
from ..config import get_settings
from ..extraction.service import ForgottenCheckFailed, get_extraction_service
from ..memory.semantic import ALIKE, MARKED
from ..models import Entity, compute_claim_hash, is_report
from .metrics import ConsolidationMetrics

if TYPE_CHECKING:
    from ..memory.consolidation_store import ConsolidationStore
    from ..memory.interface import AgentMemory

logger = logging.getLogger(__name__)

# Wait budget for batched background embeds. A single batched request resolves
# one Future — it must outlive the 30s chat-sized default when the embedding
# queue is busy with document-ingestion slices (ingestion itself waits 600s).
_BG_EMBED_TIMEOUT_S = 300.0


def _said_at(turn: dict[str, Any]) -> datetime | None:
    """When a message was said, as the store gives it."""
    said_at = turn.get("said_at")
    return datetime.fromisoformat(said_at) if isinstance(said_at, str) else None


def _known_word_for_word(
    store: ConsolidationStore, claim: str, user_id: str, channel: str, said_at: datetime | None = None,
) -> dict[str, Any] | None:
    """
    The fact that says the claim word for word, whatever its case and spacing (``id``,
    ``in_use``). A fact that was replaced or forgotten counts if the claim was said before
    that. Said afterwards, the claim is news. Without a time every such fact counts.

    Uses claim_hash for indexed lookup when available, falls back to normalized
    string comparison for legacy facts without hash.
    """
    return (
        store.fact_with_hash(user_id, channel, compute_claim_hash(claim), said_at)
        or store.legacy_fact_with_claim(user_id, channel, " ".join(claim.lower().split()), said_at)
    )


def _of_another_time(claim: str, temporal_context: str | None, fact: dict[str, Any]) -> bool:
    """Whether a claim says of a fact, in the same words, that it is over or holds again. "No longer
    works there" is stored as "works there", with a past time."""
    return (
        compute_claim_hash(claim) == compute_claim_hash(fact["claim"])
        and (temporal_context == "past") != (fact["temporal_context"] == "past")
    )


def _nearly_the_same(
    store: ConsolidationStore, claim_embedding: list[float], user_id: str, channel: str, threshold: float,
) -> list[dict[str, Any]]:
    """
    The facts in use that say nearly the same as a claim: those that score above `threshold`,
    nearest first.

    Whether one is repeated is the model's to say (`check_contradictions`): "on Tuesday"
    and "on Wednesday" score far above any threshold that catches a repetition. When the
    search fails there is none, so that a new fact is still stored.
    """
    try:
        return store.similar_facts(claim_embedding, user_id, channel, threshold, 3)
    except Exception as e:
        logger.warning(f"Semantic duplicate check failed: {e}")
        return []


async def _says_what_was_forgotten(
    store: ConsolidationStore, extraction_service, claim: str, embedding: list[float], user_id: str,
    channel: str, metrics: ConsolidationMetrics, said_at: datetime | None = None, seen: list[str] | None = None,
) -> str | None:
    """The fact that the user has had forgotten since `said_at` (without a time: ever) and that a claim
    says, in its words, in others or with more. When the model gives no clear answer, what sounds like it
    counts; when it can't be asked, not at the second try either, `ForgottenCheckFailed` is raised.

    What the claim was compared with goes into `seen`. The user may have more forgotten while the
    model thinks, so this looks again until there is nothing new."""
    seen = [] if seen is None else seen
    while forgotten := store.forgotten_facts(embedding, user_id, channel, ALIKE, said_at, seen):
        for fact in forgotten:
            if compute_claim_hash(fact["claim"]) == compute_claim_hash(claim):
                return fact["id"]
        metrics.contradiction_calls += 1
        alike = [fact["claim"] for fact in forgotten]
        try:
            says = await extraction_service.says_again(claim, alike)
        except ForgottenCheckFailed:
            says = await extraction_service.says_again(claim, alike)
        if says is not False:
            return forgotten[0]["id"]
        seen += [fact["id"] for fact in forgotten]
    return None


def _stands_in(name: Any, sentences: list[str]) -> bool:
    """Whether a name stands as a word in one of the sentences, whatever its case."""
    words = str(name or "").strip()
    return bool(words) and any(re.search(rf"(?<!\w){re.escape(words)}(?!\w)", said, re.IGNORECASE) for said in sentences)


async def _leave_out_what_was_forgotten(
    memory: AgentMemory, store: ConsolidationStore, extraction_service, found: Any, user_id: str, channel: str,
    metrics: ConsolidationMetrics, turns: list[dict[str, Any]] | None = None,
) -> None:
    """Take from what was found in `turns` what the user has had forgotten since they were said: the claims,
    the descriptions and the relations that say it. Without `turns` it counts whenever it was forgotten: no
    agent brings it back. "Sister of" says what "User's sister is Ada" says, so whoever is named by what is
    left out, or by what was forgotten, gets neither a description nor a relation.

    Each claim that stays keeps what it was compared with (``checked``), so that nobody is asked twice.
    Raises `ForgottenCheckFailed` when the model can't be asked."""
    times = {turn.get("id"): _said_at(turn) for turn in turns or []}
    said = [time for time in times.values() if time]
    last = max(said, default=None)  # no forgetting lies between the messages that are read together
    gone = [claim for claim, at in memory.semantic.forgotten_claims(user_id, channel, to_learn=True) if last is None or at >= last]
    if not gone:
        return

    async def says_it(sentence: str, said_at: datetime | None, seen: list[str]) -> bool:
        try:
            vector = get_embedder().embed([sentence], timeout=_BG_EMBED_TIMEOUT_S)[0]
        except Exception:  # noqa: BLE001
            _require_embedder()
            return False  # it fails for its own sake, and is not learned either
        return bool(await _says_what_was_forgotten(store, extraction_service, sentence, vector, user_id, channel, metrics, said_at, seen))

    stays = []
    for fact in found.facts:
        claim, seen = fact.get("claim"), []
        if claim and await says_it(claim, times.get(fact.get("source_turn_id")) or last, seen):
            gone.append(claim)
            gone += [name for name in fact.get("entity_names") or [] if isinstance(name, str) and name.strip().lower() not in _THE_USER]
            metrics.duplicates_skipped += 1
            continue
        fact["checked"] = seen
        stays.append(fact)
    found.facts = stays
    for entity in found.entities:
        name, description = entity.get("name"), entity.get("description")
        if description and (_stands_in(name, gone) or await says_it(f"{name}: {description}", last, [])):
            entity["description"] = None
            if str(name).strip().lower() not in _THE_USER:
                gone.append(str(name))
    found.relationships = [r for r in found.relationships if not any(
        str(r.get(end)).strip().lower() not in _THE_USER and _stands_in(r.get(end), gone) for end in ("source", "target"))]


# Every claim names the user: that says nothing about whom it is about.
_THE_USER = frozenset({"user", "the user"})


def _get_contradiction_candidates(
    store: ConsolidationStore,
    claim: str,
    claim_embedding: list[float],
    entity_names: list[str],
    user_id: str,
    channel: str,
    similarity_threshold: float = 0.5,
    max_candidates: int = 10,
) -> list[dict[str, Any]]:
    """
    Find facts that might contradict a new claim using entity-scoped
    retrieval + embedding similarity (Layer 2 of the verification pipeline).
    A related fact is only a candidate: whether the two clash is the model's to say.

    Strategy:
    1. Entity-scoped: Find all active facts about the same entities
    2. Embedding similarity: Vector search for semantically similar facts
    3. Merge + deduplicate, order by similarity descending

    Args:
        store: The sweep's ConsolidationStore
        claim: The new fact claim text
        claim_embedding: Embedding vector for the new claim
        entity_names: Entity names mentioned in the new fact
        user_id: User ID
        channel: Memory channel
        similarity_threshold: Min cosine similarity for vector search
        max_candidates: Max candidates to return

    Returns:
        List of candidate facts with id, claim, confidence, temporal_context, similarity_score
    """
    seen_ids: set = set()
    candidates: list[dict[str, Any]] = []

    # Strategy 1: Entity-scoped retrieval
    if entity_names:
        entity_names_lower = [n.lower() for n in entity_names]
        try:
            entity_result = store.facts_about_entities(
                entity_names_lower, user_id, channel, max_candidates,
            )
            for record in entity_result:
                fid = record["id"]
                if fid not in seen_ids:
                    seen_ids.add(fid)
                    candidates.append(dict(record))
        except Exception as e:
            logger.debug(f"Entity-scoped contradiction search failed: {e}")

    # Strategy 2: Embedding similarity search
    try:
        vector_result = store.similar_facts(
            claim_embedding, user_id, channel, similarity_threshold, max_candidates,
        )
        for record in vector_result:
            fid = record["id"]
            if fid not in seen_ids:
                seen_ids.add(fid)
                candidates.append(dict(record))
    except Exception as e:
        logger.warning(
            f"Vector contradiction search failed [{type(e).__name__}] "
            f"(index missing or param shape mismatch): {e}"
        )

    # Sort by similarity descending, cap at max_candidates
    candidates.sort(key=lambda c: c.get("similarity_score", 0), reverse=True)
    return candidates[:max_candidates]


def _get_memory_for_user(user_id: str, channel: str = "_default") -> AgentMemory:
    """
    Get or create an AgentMemory instance for a user.

    Args:
        user_id: User ID
        channel: Memory channel (default: "_default")

    Returns:
        AgentMemory instance
    """
    from ..memory.interface import AgentMemory
    return AgentMemory(user_id=user_id, channel=channel)


def _get_recent_facts(
    store: ConsolidationStore,
    user_id: str,
    channel: str,
    limit: int = 30,
) -> list[dict[str, Any]]:
    """
    Get recent facts for a user/channel for contradiction detection.

    Args:
        store: The sweep's ConsolidationStore
        user_id: User ID
        channel: Memory channel
        limit: Maximum facts to return

    Returns:
        List of facts with id, claim, confidence, created_at
    """
    return store.recent_facts(user_id, channel, limit)


def _handle_user_correction(
    memory: AgentMemory,
    store: ConsolidationStore,
    correction,
    user_id: str,
    channel: str,
    turn: dict[str, Any],
    forgotten: str | None = None,
) -> bool:
    """
    Handle a user correction by finding and superseding the original fact.

    Args:
        memory: AgentMemory instance
        store: The sweep's ConsolidationStore
        correction: CorrectionResult with original_claim and corrected_claim
        user_id: User ID
        channel: Memory channel
        turn: The message that corrects it
        forgotten: The fact that says the corrected value and was forgotten since, if there is one

    Returns:
        True if a fact was superseded
    """
    from ..models import Fact

    if not correction.original_claim:
        logger.debug("Correction detected but no original claim extracted")
        return False

    # Find facts that might match the original claim (fuzzy match)
    original_lower = correction.original_claim.strip().lower()
    if not original_lower:
        # Only whitespace: it names no fact, and an empty needle would match them all.
        logger.debug("Correction detected but its original claim is blank")
        return False

    matching_facts = store.facts_containing(user_id, channel, original_lower[:50])

    if not matching_facts:
        logger.debug(f"No matching fact found for correction: {original_lower[:50]}...")
        return False

    # Use the most recent match
    original_fact = matching_facts[0]
    if compute_claim_hash(original_fact["claim"]) == compute_claim_hash(correction.corrected_claim or ""):
        return False  # corrected already: the message is read a second time
    said_at = _said_at(turn)
    if store.said_later(original_fact["id"], user_id, said_at):
        return False  # an older message is read late: the fact is the newer word
    known = _known_word_for_word(store, correction.corrected_claim, user_id, channel, said_at) if correction.corrected_claim else None
    there = forgotten or (known["id"] if known else None)
    if there:
        # The new value is in use already, or it was replaced or forgotten since. The old one is wrong all the same.
        store.said_again(there, turn.get("id"), user_id, channel)
        memory.semantic.retire_fact(original_fact["id"], there, user_id, channel, said_at)
        return True
    logger.info(f"Found fact to correct: {original_fact['claim'][:50]}...")

    # Create new fact with corrected claim
    if correction.corrected_claim:
        new_fact = Fact(
            claim=correction.corrected_claim,
            confidence=0.9,  # High confidence for user corrections
            source="user_correction",
            source_turn_id=turn.get("id"),
        )

        # Generate embedding for new fact
        new_fact.embedding = get_embedder().embed([new_fact.claim], timeout=_BG_EMBED_TIMEOUT_S)[0]

        # Supersede via semantic memory
        memory.semantic.supersede_fact(
            original_fact_id=original_fact['id'],
            new_fact=new_fact,
            user_id=user_id,
            channel=channel,
            reason="user_correction",
            at=said_at,
        )
        return True

    return False


async def _apply_correction(
    memory: AgentMemory, store: ConsolidationStore, extraction_service, correction, user_id: str, channel: str,
    turn: dict[str, Any], conv_id: str, metrics: ConsolidationMetrics, errors: list[str],
) -> bool:
    """`_handle_user_correction`, with a second try when it fails. Raises when the embedder is
    silent: then the messages wait. One that fails twice fails for its own sake."""
    claim, failure = correction.corrected_claim, None
    for _ in range(2):
        try:
            forgotten = await _says_what_was_forgotten(
                store, extraction_service, claim, get_embedder().embed([claim], timeout=_BG_EMBED_TIMEOUT_S)[0],
                user_id, channel, metrics, _said_at(turn),
            ) if claim else None
            return _handle_user_correction(memory, store, correction, user_id, channel, turn, forgotten)
        except ForgottenCheckFailed:
            raise  # nobody could say whether it may be learned: the message waits
        except Exception as e:  # noqa: BLE001
            failure = e
            _require_embedder()
    logger.warning(f"Failed to apply a correction: {failure}")
    metrics.storage_errors += 1
    errors.append(f"correction:{conv_id}:{failure}")
    return False


def _handle_contradiction(
    memory: AgentMemory,
    store: ConsolidationStore,
    fact_dict: dict[str, Any],
    contradiction,
    user_id: str,
    channel: str,
    salience: float = 0.5,
) -> str:
    """
    Handle a contradiction between a new fact and an existing fact.

    Args:
        memory: AgentMemory instance
        store: The sweep's ConsolidationStore (unused; the semantic memory writes)
        fact_dict: The new fact data
        contradiction: ContradictionResult with resolution
        user_id: User ID
        channel: Memory channel
        salience: The salience of a fact that takes the old one's place

    Returns:
        Action taken: 'superseded', 'skipped', 'flagged', 'stored'
    """
    from ..models import Fact

    resolution = contradiction.resolution.lower() if contradiction.resolution else "flag_review"

    if resolution == "prefer_new":
        # Supersede the old fact with the new one
        if contradiction.contradicting_fact_id:
            new_fact = Fact(
                claim=fact_dict["claim"],
                confidence=fact_dict.get("confidence", 0.7),
                source="extraction",
                source_turn_id=fact_dict.get("source_turn_id"),
                temporal_context=fact_dict.get("temporal_context"),
                salience=salience,
            )

            embedder = get_embedder()
            new_fact.embedding = embedder.embed_single(new_fact.claim)

            if memory.semantic.supersede_fact(
                original_fact_id=contradiction.contradicting_fact_id,
                new_fact=new_fact,
                user_id=user_id,
                channel=channel,
                reason="contradiction_prefer_new",
                at=fact_dict.get("said_at"),
            ) is None:
                return "stored"  # nothing to replace: the caller stores it like any other fact
            logger.info(f"Superseded contradicting fact: {contradiction.contradicting_fact_id}")
            return "superseded"

    elif resolution == "prefer_old":
        # Don't store the new fact
        logger.info(f"Skipping new fact due to contradiction: {fact_dict['claim'][:50]}...")
        return "skipped"

    else:  # flag_review
        # Store the new fact but flag it for review
        fact_dict["flagged_for_review"] = True
        logger.info(f"Flagging fact for review due to contradiction: {fact_dict['claim'][:50]}...")
        return "flagged"

    return "stored"


def _resolve_entity_semantic(
    memory: AgentMemory,
    name: str,
    etype: str | None,
    embedding: list[float] | None,
    user_id: str,
    channel: str,
    metrics: ConsolidationMetrics,
) -> dict[str, Any] | None:
    """Vector-band entity resolution (§2.10 Slice 1, Bug 3).

    Consults `vector_search_entities` after exact name/alias/slug matching has
    missed. The top *eligible* candidate (same type when etype given; never an
    Agent on either side — INV-3) decides:

      score >= entity_linking_auto_threshold  → return the match (auto-link)
      below → None (mint new)

    Note: vector_search_entities bumps access_count as a side effect — one
    write-path bump per candidate lookup is negligible vs recall traffic, but
    decay tuning should know it exists.
    """
    if embedding is None or (etype or "") == "Agent":
        return None
    try:
        candidates = memory.semantic.vector_search_entities(
            embedding, top_k=3, user_id=user_id, channel=channel,
        )
    except Exception as e:
        logger.debug(f"semantic entity lookup failed for '{name}': {e}")
        return None

    for cand in candidates:
        if (cand.get("type") or "") == "Agent":
            continue
        if etype and cand.get("type") and cand["type"] != etype:
            continue
        score = float(cand.get("score") or 0.0)
        if score >= get_settings().entity_linking_auto_threshold:
            metrics.entities_semantic_linked += 1
            logger.debug(
                f"semantic-link: '{name}' → '{cand.get('name')}' "
                f"({cand.get('id')}) score={score:.3f}"
            )
            return cand
        return None  # top eligible candidate decides; weaker ones can't outrank it
    return None


def _resolve_and_prepare_entities(
    memory: AgentMemory,
    extracted_entities: list[dict[str, Any]],
    entity_map: dict[str, str],
    user_id: str,
    channel: str,
    conv_id: str,
    metrics: ConsolidationMetrics,
    errors: list[str],
) -> tuple[list[Entity], int, int]:
    """
    Resolve each extracted entity dict against the existing store before storage.

    Resolution order:
      1. Honor LLM-supplied `existing_entity_id` if it points to an in-scope entity.
      1.5. Batch-local pending index (name/alias/slug against entities already
           prepared in THIS batch) — without it, two mentions of the same new
           entity in one conversation mint two nodes: the stored lookup below
           can't see unstored batch-mates.
      2. `find_entity_by_name_or_alias` (name → alias → slug).
      3. Otherwise treat as new and prepare an Entity for batch insert.

    On reuse, fold in any new aliases / description / properties without clobbering
    populated values. Populates `entity_map` (lowercase name → entity id) so the
    fact-linking + relationship-linking passes downstream see both new and reused ids.

    Returns (entities_to_store, num_reused, total_entities_resolved).
    """
    from ..memory.semantic import entity_slug

    entities_to_store: list[Entity] = []
    reused = 0
    semantic = memory.semantic
    # Batch-local index over pending (unstored) entities: lowercase name, every
    # alias, and the alnum slug of each — same normalizer the stored lookup uses.
    pending_index: dict[str, Entity] = {}

    def _index_pending(ent: Entity) -> None:
        keys = {ent.name.lower(), entity_slug(ent.name)}
        for alias in ent.aliases:
            keys.add(alias.lower())
            keys.add(entity_slug(alias))
        for key in keys:
            if key:
                pending_index.setdefault(key, ent)

    for entity_dict in extracted_entities:
        try:
            name = entity_dict.get("name")
            etype = entity_dict.get("type")
            if not name or not etype:
                logger.warning(f"Skipping entity with missing name/type: {entity_dict}")
                continue

            llm_aliases = [a for a in entity_dict.get("aliases", []) if a]
            llm_description = entity_dict.get("description")
            llm_properties = entity_dict.get("properties") or None

            # 1) LLM-supplied existing_entity_id
            existing_id = entity_dict.get("existing_entity_id")
            resolved = None
            if existing_id:
                resolved = semantic.get_entity_by_id(existing_id, user_id)
                if not resolved:
                    logger.debug(
                        f"existing_entity_id {existing_id} not found in scope; "
                        f"falling back to name lookup for '{name}'"
                    )

            # 1.5) Batch-local pending match — probe with the candidate's name
            # AND its aliases (an alias may be the form a batch-mate used).
            if not resolved:
                pending = None
                for probe in [name, *llm_aliases]:
                    pending = (pending_index.get(probe.lower())
                               or pending_index.get(entity_slug(probe)))
                    if pending is not None:
                        break
                if pending is not None:
                    for alias in [name, *llm_aliases]:
                        if (alias.lower() != pending.name.lower()
                                and alias.lower() not in {a.lower() for a in pending.aliases}):
                            pending.aliases.append(alias)
                    if llm_description and not pending.description:
                        pending.description = llm_description
                    pending.salience = max(
                        pending.salience, entity_dict.get("confidence", 0.5))
                    entity_map[name.lower()] = pending.id
                    _index_pending(pending)  # new aliases become keys
                    metrics.entities_deduped_in_batch += 1
                    continue

            # 2) Name / alias / slug lookup
            if not resolved:
                resolved = semantic.find_entity_by_name_or_alias(
                    name=name, user_id=user_id, channel=channel,
                )

            # 2.5) Semantic band: embedding similarity against stored entities
            # (catches "RAG" vs "Retrieval-Augmented Generation" — lexically
            # disjoint forms of the same thing). Auto-link only above the
            # conservative threshold.
            candidate_embedding: list[float] | None = None
            if not resolved and get_settings().semantic_entity_linking_enabled:
                try:
                    candidate_embedding = memory.embedder.embed_single(
                        Entity.compute_embedding_text(name, llm_description, etype)
                    )
                except Exception as e:
                    logger.debug(f"candidate embed failed for '{name}': {e}")
                resolved = _resolve_entity_semantic(
                    memory, name, etype, candidate_embedding,
                    user_id, channel, metrics,
                )

            if resolved:
                resolved_id = resolved["id"]
                # Fold in any new aliases / fill description if missing.
                # The LLM's `name` itself becomes an alias if it differs from canonical.
                merged_aliases = list(llm_aliases)
                if name.lower() != (resolved.get("name") or "").lower():
                    merged_aliases.append(name)
                try:
                    semantic.merge_entity_aliases(
                        entity_id=resolved_id,
                        user_id=user_id,
                        aliases=merged_aliases,
                        description=llm_description,
                        properties=llm_properties,
                    )
                except Exception as merge_err:
                    logger.warning(
                        f"merge_entity_aliases failed for {resolved_id}: {merge_err}"
                    )

                entity_map[name.lower()] = resolved_id
                # Also map canonical name for downstream relationship resolution
                canonical = resolved.get("name")
                if canonical:
                    entity_map[canonical.lower()] = resolved_id
                reused += 1
                metrics.entities_reused += 1
                continue

            # 3) New entity (reuse the band-lookup vector — embed once)
            entity = Entity(
                id=str(uuid4()),
                name=name,
                type=etype,
                description=llm_description,
                aliases=llm_aliases,
                properties=llm_properties or {},
                salience=entity_dict.get("confidence", 0.5),
                embedding=candidate_embedding,
            )
            entities_to_store.append(entity)
            entity_map[name.lower()] = entity.id
            _index_pending(entity)

        except Exception as e:
            logger.warning(f"Failed to prepare entity {entity_dict.get('name')}: {e}")
            metrics.storage_errors += 1
            errors.append(f"entity_prep:{conv_id}:{e}")

    return entities_to_store, reused, len(entities_to_store) + reused


def _batch_store_entities(
    store: ConsolidationStore,
    entities: list[Entity],
    conv_id: str,
    user_id: str,
    channel: str,
) -> int:
    """
    Store multiple entities in one batched write.

    Args:
        store: The sweep's ConsolidationStore
        entities: List of Entity objects to store
        conv_id: Conversation ID for MENTIONS relationship
        user_id: User ID
        channel: Memory channel

    Returns:
        Number of entities stored
    """
    if not entities:
        return 0

    # Batch upsert entities and create MENTIONS relationships
    store.store_entities(entities, conv_id, user_id, channel)

    return len(entities)


def _resolve_relationship_endpoint(
    name: str,
    memory: AgentMemory,
    user_id: str,
    channel: str,
    entity_map: dict[str, str],
    metrics: ConsolidationMetrics | None,
) -> str | None:
    """Recover a relationship endpoint missing from the batch entity_map.

    Exact name/alias/slug lookup first, then the semantic auto-band only
    (nothing less certain for endpoints — a wrong edge anchor is worse than a
    dropped edge). Successful resolutions are cached into entity_map so later
    rels in the same batch hit the fast path.
    """
    try:
        found = memory.semantic.find_entity_by_name_or_alias(
            name=name, user_id=user_id, channel=channel,
        )
        if found:
            entity_map[name.lower()] = found["id"]
            return found["id"]
        if get_settings().semantic_entity_linking_enabled and metrics is not None:
            embedding = memory.embedder.embed_single(
                Entity.compute_embedding_text(name, None, "Concept")
            )
            cand = _resolve_entity_semantic(
                memory, name, None, embedding, user_id, channel, metrics,
            )
            if cand:
                entity_map[name.lower()] = cand["id"]
                return cand["id"]
    except Exception as e:
        logger.debug(f"relationship endpoint recovery failed for '{name}': {e}")
    return None


def _batch_store_relationships(
    store: ConsolidationStore,
    relationships: list[dict[str, Any]],
    entity_map: dict[str, str],
    memory: AgentMemory | None = None,
    user_id: str | None = None,
    channel: str | None = None,
    metrics: ConsolidationMetrics | None = None,
) -> int:
    """
    Store multiple relationships in one batched write.

    Endpoints missing from `entity_map` are recovered via store lookup + the
    semantic auto-band when `memory` is provided; irrecoverable relationships
    are counted (`metrics.relationships_dropped`) and logged — previously they
    were dropped silently (a hidden cause of graph edge sparsity).

    Args:
        store: The sweep's ConsolidationStore
        relationships: List of relationship dictionaries
        entity_map: Map of lowercase entity name to entity ID
        memory/user_id/channel/metrics: enable endpoint recovery when given

    Returns:
        Number of relationships stored
    """
    if not relationships:
        return 0

    # Filter to only relationships with valid entity mappings
    valid_rels = []
    for rel in relationships:
        source_id = entity_map.get(rel["source"].lower())
        target_id = entity_map.get(rel["target"].lower())
        if memory is not None and user_id is not None and channel is not None:
            if not source_id:
                source_id = _resolve_relationship_endpoint(
                    rel["source"], memory, user_id, channel, entity_map, metrics)
            if not target_id:
                target_id = _resolve_relationship_endpoint(
                    rel["target"], memory, user_id, channel, entity_map, metrics)
        if source_id and target_id:
            valid_rels.append({
                "source_id": source_id,
                "target_id": target_id,
                "rel_type": rel["type"],
                "confidence": rel.get("confidence", 0.7),
            })
        else:
            logger.debug(
                f"dropping relationship {rel.get('source')!r}-[{rel.get('type')!r}]->"
                f"{rel.get('target')!r}: unresolved endpoint(s)"
            )
            if metrics is not None:
                metrics.relationships_dropped += 1

    if not valid_rels:
        return 0

    store.store_relationships(valid_rels, user_id=user_id)

    return len(valid_rels)


def _resolve_subject_channel(
    subject: str | None,
    active_channel: str,
    agent_id: str | None,
    subject_agent_id: str | None = None,
) -> str:
    """Map a fact's subject to the channel it belongs in.

    Facts are extracted from both user and assistant turns; routing by *subject*
    (not turn role) keeps the user's memory and each agent's self-knowledge from
    bleeding into each other:
      - a fact attributed to a *specific* agent (``subject_agent_id``, resolved from
        the LLM-supplied name) → that agent's ``_self_{subject_agent_id}`` — so a
        directive aimed at Mobius lands in Mobius's memory, not Atlas's;
      - a bare ``agent`` subject (the conversation's addressed/producing agent) →
        ``_self_{agent_id}`` (legacy fallback);
      - ``user`` / ``third_party`` / agent-without-an-agent → the active channel.
    """
    if subject == "agent" and subject_agent_id:
        return f"_self_{subject_agent_id}"
    if subject == "agent" and agent_id:
        return f"_self_{agent_id}"
    return active_channel


def _get_or_create_memory(
    memory_cache: dict[str, AgentMemory],
    user_id: str,
    channel: str,
    agent_id: str | None = None,
) -> AgentMemory:
    """Return a cached AgentMemory for (user_id, channel), creating it if needed."""
    cache_key = f"{user_id}:{channel}"
    mem = memory_cache.get(cache_key)
    if mem is None:
        from ..memory.interface import AgentMemory as _AM
        mem = _AM(user_id=user_id, channel=channel, agent_id=agent_id)
        memory_cache[cache_key] = mem
    return mem


def _make_subject_router(
    memory_cache: dict[str, AgentMemory],
    user_id: str,
    active_channel: str,
    agent_id: str | None,
) -> Callable[[dict[str, Any]], tuple[AgentMemory, str]]:
    """Build a ``route(fact) -> (memory, channel)`` closure for fact storage.

    The fact dict carries ``subject`` and an optional ``subject_agent_id`` (the
    specific agent the fact concerns, resolved from the LLM-supplied name). The
    active-channel memory is expected to already be cached; cross-subject targets
    (any agent's self-channel) are built lazily on first use, so a single
    conversation can fan facts out to several agents' ``_self_`` channels.
    """
    def route(fact: dict[str, Any]) -> tuple[AgentMemory, str]:
        channel = _resolve_subject_channel(
            fact.get("subject"), active_channel, agent_id,
            subject_agent_id=fact.get("subject_agent_id"),
        )
        return _get_or_create_memory(memory_cache, user_id, channel, agent_id), channel

    return route


def _ensure_agent_entities(
    store: ConsolidationStore,
    memory_cache: dict[str, AgentMemory],
    user_id: str,
    roster: list[dict[str, str]],
) -> None:
    """Upsert one first-class ``Agent`` entity per roster member, in ``_global``.

    Makes agents linkable like any other entity: a fact about "Mobius" resolves
    (via ``find_entity_by_name_or_alias``, which searches the fact's channel +
    ``_global``) to this node, whose canonical key is ``properties.agent_id`` —
    the source of truth, stable across renames. The display name is stamped at
    write-time (the kit can't reach ``ProfileManager``).

    The node lives in ``_global`` so a single entity serves every channel
    (``_self_*`` + active), and the id is scoped ``agent:{user_id}:{agent_id}``
    so it is one-per-user (no cross-user bleed) and idempotent. Failures never
    abort consolidation.
    """
    if not roster:
        return
    from ..models import Entity

    for member in roster:
        agent_id = (member or {}).get("agent_id")
        if not agent_id:
            continue
        ent_id = f"agent:{user_id}:{agent_id}"
        name = member.get("name") or agent_id
        try:
            if store.entity_exists(ent_id, user_id=user_id):
                continue
            mem = _get_or_create_memory(memory_cache, user_id, "_global")
            mem.upsert_entity(Entity(
                id=ent_id,
                name=name,
                type="Agent",
                description=f"AI agent (id {agent_id})",
                properties={"agent_id": agent_id},
            ))
        except Exception as e:  # noqa: BLE001 — never let this abort consolidation
            logger.debug(f"ensure_agent_entity failed for {agent_id}: {e}")


def _resolve_fact_entity_ids(
    memory: AgentMemory,
    store: ConsolidationStore,
    entity_names: list[str],
    entity_map: dict[str, str],
    user_id: str,
    channel: str,
    conv_id: str,
    metrics: ConsolidationMetrics,
) -> list[str]:
    """Resolve a fact's ``entity_names`` to entity ids, bulletproofing the ABOUT link.

    A fact's entity_names previously linked only when the exact lowercased name was in
    the batch-local ``entity_map`` — so cross-batch entities, alias/variant forms, and
    names the LLM mentioned but didn't list as entities were silently dropped, leaving
    facts orphaned (no ``(Fact)-[:ABOUT]->(Entity)`` edge). This resolves each name via:

      1. ``entity_map``                              — fast path (this batch)
      2. ``find_entity_by_name_or_alias``            — name / alias / slug, across the store
      3. auto-create a stub :Entity (if enabled)     — so the link is never lost

    Every resolution is cached back into ``entity_map``. Returns a deduped,
    order-preserving list of entity ids. Records recovery + stub metrics.
    """
    settings = get_settings()
    ids: list[str] = []
    seen: set = set()

    for raw in entity_names or []:
        name = (raw or "").strip()
        if not name:
            continue
        key = name.lower()

        # 1) Batch fast path
        eid = entity_map.get(key)

        # 2) Store lookup (cross-batch / alias / slug)
        if not eid:
            try:
                resolved = memory.semantic.find_entity_by_name_or_alias(
                    name=name, user_id=user_id, channel=channel,
                )
            except Exception as e:  # noqa: BLE001 — never let linking abort fact storage
                logger.debug(f"Entity lookup failed for '{name}': {e}")
                resolved = None
            if resolved:
                eid = resolved["id"]
                entity_map[key] = eid
                metrics.fact_entity_links_recovered += 1

        # 3) Auto-create a stub so the fact is never orphaned
        if not eid and settings.link_autocreate_stub_entities:
            try:
                stub = Entity(
                    id=str(uuid4()),
                    name=name,
                    type="Concept",  # unknown type; enriched on a later real mention
                    salience=0.3,
                )
                # Persist immediately so the subsequent learn_fact MATCH finds it.
                _batch_store_entities(store, [stub], conv_id, user_id, channel)
                eid = stub.id
                entity_map[key] = eid
                metrics.fact_entity_stubs_created += 1
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Stub entity creation failed for '{name}': {e}")
                eid = None

        if eid and eid not in seen:
            seen.add(eid)
            ids.append(eid)

    return ids


# Candidate name regex: capitalized words (incl. inner caps like PostgreSQL),
# acronyms (2-6 caps), and quoted spans. Cheap pre-pass; the LLM normalizes.
_NAME_CANDIDATE_RE = re.compile(
    r'"([^"\n]{2,40})"'                       # double-quoted spans
    r"|'([^'\n]{2,40})'"                      # single-quoted spans
    r"|\b([A-Z][A-Za-z0-9+#.\-]{1,30}"
    r"(?:\s+[A-Z][A-Za-z0-9+#.\-]{1,30}){0,3})\b"  # Capitalized name (1-4 words)
    r"|\b([A-Z]{2,6})\b"                       # ALL-CAPS acronyms
)

# Stopwords stripped from the candidate set — words that match the capitalized
# regex but rarely refer to extractable entities.
_NAME_STOPWORDS = frozenset({
    "I", "I'm", "I'd", "I've", "I'll", "My", "Me", "Mine",
    "You", "Your", "We", "Our", "He", "She", "They", "Their",
    "The", "A", "An", "This", "That", "These", "Those",
    "Yes", "No", "Ok", "Okay", "Sure", "Thanks", "Hi", "Hello", "Hey",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
})


def _extract_name_candidates(text: str, max_candidates: int = 12) -> list[str]:
    """Cheap regex pre-pass: pull proper-noun-shaped tokens from a turn."""
    if not text:
        return []
    # Preserve original casing of first occurrence; dedup by lowercase
    seen_lower: set[str] = set()
    out: list[str] = []
    for match in _NAME_CANDIDATE_RE.finditer(text):
        candidate = next((g for g in match.groups() if g), None)
        if not candidate:
            continue
        candidate = candidate.strip()
        if len(candidate) < 2 or candidate in _NAME_STOPWORDS:
            continue
        key = candidate.lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)
        out.append(candidate)
        if len(out) >= max_candidates:
            break
    return out


def _build_scope_context(
    memory: AgentMemory,
    text: str,
    user_id: str,
    channel: str,
    max_entities: int = 8,
    max_facts_per_entity: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build (known_entities, known_facts) for the extraction prompt.

    Pulls existing entities matching capitalized tokens in the turn (case-insensitive
    name/alias/slug), plus the top facts attached to those entities. Caps total
    entities at `max_entities` and total facts at `max_entities * max_facts_per_entity`.
    Returns ([], []) when nothing relevant is in scope — the prompt then renders
    "(none)" blocks and the call behaves like the old stateless extraction.
    """
    candidates = _extract_name_candidates(text)
    if not candidates:
        return [], []

    semantic = memory.semantic
    entities: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for name in candidates:
        if len(entities) >= max_entities:
            break
        try:
            match = semantic.find_entity_by_name_or_alias(
                name=name, user_id=user_id, channel=channel,
            )
        except Exception as e:
            logger.debug(f"scope-context lookup failed for {name!r}: {e}")
            continue
        if match and match["id"] not in seen_ids:
            entities.append(match)
            seen_ids.add(match["id"])

    if not entities:
        return [], []

    # Pull a few facts per entity. `get_entity_facts_and_relationships` returns
    # facts ordered by confidence DESC, so a head slice is fine.
    facts: list[dict[str, Any]] = []
    fact_ids: set[str] = set()
    for ent in entities:
        try:
            ctx = semantic.get_entity_facts_and_relationships(ent["id"], user_id)
        except Exception as e:
            logger.debug(f"fact fetch failed for {ent['id']}: {e}")
            continue
        for f in (ctx.get("facts") or [])[:max_facts_per_entity]:
            fid = f.get("id")
            if fid and fid not in fact_ids:
                facts.append(f)
                fact_ids.add(fid)

    return entities, facts


# --- Consolidation pipeline: per-stage helpers + coordinator ---------------
#
# `consolidate_episodic_to_semantic` below is a thin coordinator. The work of a
# single conversation is split across the helpers in this section so each stage
# is independently testable. All helpers share the phase's open ``store`` (a
# ``ConsolidationStore``: every query the sweep runs, behind one store session) and
# mutate the passed-in ``metrics`` / ``errors`` in place (mirroring the existing
# ``_resolve_and_prepare_entities`` convention) — this keeps the decomposition a
# pure relocation of the original god-function's behavior.


@dataclass
class _ConvExtraction:
    """Result of relevance-filtering + extracting one conversation's user turns."""
    relevant_turns: list[dict[str, Any]] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    facts: list[dict[str, Any]] = field(default_factory=list)
    relationships: list[dict[str, Any]] = field(default_factory=list)
    corrections_applied: int = 0
    # Why, when a part of it could not be read (its turns stay unread).
    extraction_failed: str = ""
    # Turn ids that were successfully poured over (window extracted cleanly,
    # relevant OR not; pleasantries too). These are marked ``t.consolidated`` so they are never
    # re-processed; turns of a *failed* window are omitted so they retry.
    processed_turn_ids: list[str] = field(default_factory=list)


@dataclass
class _FactStoreResult:
    """Outcome of running the fact verification pipeline for one conversation."""
    stored_fact_ids: list[str] = field(default_factory=list)
    fact_count: int = 0
    skipped_duplicates: int = 0
    contradictions_found: int = 0
    skipped_contradictions: int = 0
    # Messages that wait for the next pass, and why: something in them could not be checked. None when
    # nobody knows which message it came from.
    unread: dict[str | None, str] = field(default_factory=dict)


def _outside_extracts(records: list[Any], what: str = "conversation") -> list[Any]:
    """The records a job may take now: not those of a channel being extracted.
    A job that wrote to one meanwhile would have the extract refused, as its file no
    longer holds what the channel holds. Each channel is asked for once. Fail-open:
    Redis trouble never stalls the job."""
    from ..portability.extract import is_channel_frozen

    frozen = {scope for scope in {(r["user_id"], r["channel"]) for r in records} if is_channel_frozen(*scope)}
    kept = [r for r in records if (r["user_id"], r["channel"]) not in frozen]
    if frozen:
        logger.info(
            "Consolidation: skipping %d %s(s) in extract-frozen channels", len(records) - len(kept), what,
        )
    return kept


def _fetch_pending_conversations(
    only_conversation_id: str | None = None,
) -> tuple[list[Any], int]:
    """Discover conversations with unconsolidated user turns.

    Returns ``(records, total_conversations)`` where ``records`` are the
    conversations needing processing (limit 10) and ``total_conversations`` is the
    count seen by the debug census query. Discovery spans every user, so it
    reads through ``CrossUserStore``.
    """
    from ..memory.backend import cross_user_store

    cross_user = cross_user_store()

    # First, check what conversations exist at all (for debugging)
    conversations_found = cross_user.conversation_census()
    logger.info(f"Consolidation: Found {len(conversations_found)} conversations in memory")
    for conv in conversations_found:
        logger.debug(f"  - {conv['id']}: {conv['turn_count']} turns, consolidated={conv['consolidated']}")

    # Get recent conversations not yet processed, including user info
    # Only extract from user turns (not assistant/system/tool responses)
    # ``responder_agent_id`` (the agent that produced the immediately following turn)
    # resolves "you"/"your" per user turn in multi-agent conversations.
    # Turn-level idempotency: a turn is consolidated exactly once. Discover only
    # user turns not yet marked ``t.consolidated`` and collect only those — an
    # already-fully-consolidated conversation yields no rows, so an idempotent
    # re-sweep is a no-op (no re-pouring old turns; dedup is not the safety net).
    records = _outside_extracts(cross_user.pending_user_conversations(only_conversation_id))

    logger.info(f"Consolidation: {len(records)} conversations need processing")
    return records, len(conversations_found)


def _assemble_windows(
    turns: list[dict[str, Any]], max_tokens: int, max_turns: int, forgotten: Sequence[datetime] = (),
) -> list[list[dict[str, Any]]]:
    """Greedy token/turn-budgeted window assembly (pure, order-preserving).

    Never splits a turn; a single turn over the token budget becomes its own
    window. Sized so worst-case extraction JSON stays inside the combined
    stage's output cap. What was said before the user had something forgotten
    (`forgotten`: when) and what was said after that are read separately: a
    description comes from the whole window.
    """
    from ....tokens import estimate_tokens

    windows: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_tokens = 0
    for turn in turns:
        turn_tokens = estimate_tokens(turn.get("content") or "")
        before, now = _said_at(current[-1]) if current else None, _said_at(turn)
        apart = before and now and any(before <= at < now for at in forgotten)
        if current and (current_tokens + turn_tokens > max_tokens
                        or len(current) >= max_turns or apart):
            windows.append(current)
            current, current_tokens = [], 0
        current.append(turn)
        current_tokens += turn_tokens
    if current:
        windows.append(current)
    return windows


def _get_conversation_overview(conv_id: str) -> str | None:
    """Rolling conversation summary for the window prompt's OVERVIEW block.

    Lazy kit→agent import, best-effort by design: the summary lives in the
    chat session layer (Redis ``conv_summary:{id}``) and may simply not exist.
    """
    try:
        from agentx_ai.agent.conversation_summary_storage import get_summary
        return get_summary(conv_id)
    except Exception:
        return None


def _accumulate_registry(
    registry_entities: dict[str, dict[str, Any]],
    registry_facts: list[dict[str, Any]],
    result,
) -> None:
    """Fold a window's extractions into the rolling registry (name-lower dedup:
    union aliases, max confidence). Blunts registry echo — a re-emitted entity
    merges here before it ever reaches storage."""
    for ent in result.entities:
        name = (ent.get("name") or "").strip()
        if not name:
            continue
        key = name.lower()
        existing = registry_entities.get(key)
        if existing is None:
            registry_entities[key] = {
                "name": name,
                "type": ent.get("type"),
                "aliases": list(ent.get("aliases") or []),
                "confidence": ent.get("confidence", 0.5),
            }
        else:
            for alias in ent.get("aliases") or []:
                if alias.lower() not in {a.lower() for a in existing["aliases"]}:
                    existing["aliases"].append(alias)
            existing["confidence"] = max(
                existing["confidence"], ent.get("confidence", 0.5))
    for fact in result.facts:
        if fact.get("claim"):
            registry_facts.append({"claim": fact["claim"]})


async def _extract_from_conversation(
    turns, memory, store: ConsolidationStore, extraction_service, user_id, channel,
    conv_id, metrics, errors, roster=None, default_agent_id=None,
) -> _ConvExtraction:
    """Apply correction detection + combined relevance/extraction over a
    conversation's user turns, accumulating entities/facts/relationships.

    Windowed by default (§2.10 Slice 1): turns are pre-filtered for
    pleasantries, assembled into token-budgeted windows, and extracted one
    window per LLM call — with a rolling registry + conversation overview so
    later windows reuse earlier names. `extraction_windowing_enabled=False`
    falls back to the legacy per-turn path.

    ``roster`` ([{agent_id, name}]) lets the extractor attribute facts to specific
    agents by name; the per-turn ``responder_agent_id`` (falling back to
    ``default_agent_id``) tells it which agent "you" addresses.
    """
    if get_settings().extraction_windowing_enabled:
        return await _extract_windowed(
            turns, memory, store, extraction_service, user_id, channel,
            conv_id, metrics, errors, roster=roster,
            default_agent_id=default_agent_id,
        )
    return await _extract_per_turn(
        turns, memory, store, extraction_service, user_id, channel,
        conv_id, metrics, errors, roster=roster,
        default_agent_id=default_agent_id,
    )


async def _extract_windowed(
    turns, memory, store: ConsolidationStore, extraction_service, user_id, channel,
    conv_id, metrics, errors, roster=None, default_agent_id=None,
) -> _ConvExtraction:
    """Windowed extraction: pre-filter → per-turn corrections → windows with
    registry/overview context → split-retry on parse failure."""
    settings = get_settings()
    out = _ConvExtraction()
    relevance_start = time.perf_counter()

    # Pleasantry pre-filter BEFORE windowing (a skip must not consume budget).
    kept: list[dict[str, Any]] = []
    for turn in turns:
        metrics.turns_total += 1
        if extraction_service.is_heuristic_skip(turn.get("content") or ""):
            metrics.turns_skipped_heuristic += 1
            # Read, with nothing to learn. Left unread, it would keep its conversation among
            # the few that a sweep takes, in the place of another.
            if turn.get("id"):
                out.processed_turn_ids.append(turn["id"])
            continue
        kept.append(turn)

    # Correction detection stays per-turn (identical semantics to the legacy path).
    if settings.correction_detection_enabled:
        for turn in list(kept):
            correction = await extraction_service.check_correction(turn["content"])
            metrics.correction_calls += 1
            if correction.is_correction:
                try:
                    applied = await _apply_correction(memory, store, extraction_service, correction, user_id, channel, turn, conv_id, metrics, errors)
                except ForgottenCheckFailed as e:
                    out.extraction_failed = str(e)
                    kept.remove(turn)  # it waits, and the others do not
                    continue
                if applied:
                    out.corrections_applied += 1
                    metrics.corrections_applied += 1
                # Still extract from the turn — it may have new info

    if not kept:
        metrics.relevance_latency_ms += int((time.perf_counter() - relevance_start) * 1000)
        return out

    windows = _assemble_windows(
        kept, settings.extraction_window_max_tokens, settings.extraction_window_max_turns,
        [at for _, at in memory.semantic.forgotten_claims(user_id, channel, to_learn=True)])
    overview = _get_conversation_overview(conv_id)
    name_by_agent = {a.get("agent_id"): a.get("name") for a in (roster or [])}
    registry_entities: dict[str, dict[str, Any]] = {}
    registry_facts: list[dict[str, Any]] = []

    async def _run_window(window: list[dict[str, Any]]):
        payload = []
        for i, turn in enumerate(window, start=1):
            addressed_id = turn.get("responder_agent_id") or default_agent_id
            payload.append({
                "index": i,
                "content": turn["content"],
                "turn_id": turn.get("id"),
                "addressed_agent_id": addressed_id,
                "addressed_agent_name": name_by_agent.get(addressed_id),
            })
        scope_entities, scope_facts = _build_scope_context(
            memory=memory,
            text="\n".join(t["content"] for t in window),
            user_id=user_id,
            channel=channel,
        )
        reg_ents = list(registry_entities.values())[-settings.extraction_registry_max_entities:]
        reg_facts = registry_facts[-settings.extraction_registry_max_facts:]
        result = await extraction_service.check_relevance_and_extract_window(
            payload,
            known_entities=scope_entities,
            known_facts=scope_facts,
            registry_entities=reg_ents,
            registry_facts=reg_facts,
            conversation_overview=overview,
            roster=roster,
        )
        metrics.extraction_calls += 1
        metrics.extraction_windows += 1
        metrics.total_tokens_used += result.tokens_used
        return result

    async def _ingest(window: list[dict[str, Any]], depth: int = 0) -> None:
        result = await _run_window(window)
        if not result.success:
            # Parse failure / truncation beyond repair: split once and retry
            # each half (a smaller window ≈ smaller output). Depth-1 only.
            if depth == 0 and len(window) > 1:
                metrics.window_retries += 1
                mid = len(window) // 2
                logger.warning(
                    f"Window extraction failed for {conv_id} "
                    f"({len(window)} turns) — splitting and retrying: {result.error}"
                )
                await _ingest(window[:mid], depth=1)
                await _ingest(window[mid:], depth=1)
                return
            out.extraction_failed = result.error or "no usable answer"
            logger.warning(f"Extraction failed for window in {conv_id}: {result.error}")
            return
        if result.is_relevant:
            try:
                await _leave_out_what_was_forgotten(memory, store, extraction_service, result, user_id, channel, metrics, window)
            except ForgottenCheckFailed as e:
                out.extraction_failed = str(e)  # what is new would be lost, so this window waits
                return
        # The window extracted cleanly (relevant or not) → its turns are poured
        # over exactly once; mark them so they're never re-consolidated.
        out.processed_turn_ids.extend(t["id"] for t in window if t.get("id"))
        if result.is_relevant:
            out.relevant_turns.extend(window)
            metrics.turns_relevant += len(window)
            out.entities.extend(result.entities)
            out.facts.extend(result.facts)
            out.relationships.extend(result.relationships)
            metrics.entities_extracted += len(result.entities)
            metrics.facts_extracted += len(result.facts)
            metrics.relationships_extracted += len(result.relationships)
            _accumulate_registry(registry_entities, registry_facts, result)
        else:
            metrics.turns_skipped_llm += len(window)
            logger.debug(f"Window judged irrelevant ({len(window)} turns, {result.reason})")

    for window in windows:
        await _ingest(window)

    metrics.relevance_latency_ms += int((time.perf_counter() - relevance_start) * 1000)
    return out


async def _extract_per_turn(
    turns, memory, store: ConsolidationStore, extraction_service, user_id, channel,
    conv_id, metrics, errors, roster=None, default_agent_id=None,
) -> _ConvExtraction:
    """Legacy per-turn extraction (flag-off fallback; pre-Slice-1 behavior)."""
    out = _ConvExtraction()

    relevance_start = time.perf_counter()
    for turn in turns:
        content = turn['content']
        addressed_agent_id = turn.get('responder_agent_id') or default_agent_id
        metrics.turns_total += 1

        # Check for user corrections first (before relevance filter)
        if get_settings().correction_detection_enabled:
            correction = await extraction_service.check_correction(content)
            metrics.correction_calls += 1
            if correction.is_correction:
                try:
                    applied = await _apply_correction(memory, store, extraction_service, correction, user_id, channel, turn, conv_id, metrics, errors)
                except ForgottenCheckFailed as e:
                    out.extraction_failed = str(e)
                    continue  # this message waits
                if applied:
                    out.corrections_applied += 1
                    metrics.corrections_applied += 1
                # Still extract from the turn - it may have new info

        # Build scope context so the LLM can mark mentions with
        # existing_entity_id and emit refines_fact_id when applicable.
        scope_entities, scope_facts = _build_scope_context(
            memory=memory,
            text=content,
            user_id=user_id,
            channel=channel,
        )

        # Combined relevance + extraction in a single LLM call (~75% fewer calls)
        combined_result = await extraction_service.check_relevance_and_extract(
            content,
            known_entities=scope_entities,
            known_facts=scope_facts,
            source_turn_id=turn.get("id"),
            roster=roster,
            addressed_agent_id=addressed_agent_id,
        )
        metrics.extraction_calls += 1
        metrics.total_tokens_used += combined_result.tokens_used

        # Track extraction failures - don't mark conversation as consolidated
        if not combined_result.success:
            out.extraction_failed = combined_result.error or "no usable answer"
            logger.warning(f"Extraction failed for turn in {conv_id}: {combined_result.error}")
            continue  # Skip this turn but continue with others

        if combined_result.is_relevant:
            try:
                await _leave_out_what_was_forgotten(memory, store, extraction_service, combined_result, user_id, channel, metrics, [turn])
            except ForgottenCheckFailed as e:
                out.extraction_failed = str(e)
                continue  # this message waits

        # Extracted cleanly (relevant or not) → mark it processed-once.
        if turn.get("id"):
            out.processed_turn_ids.append(turn["id"])

        if combined_result.is_relevant:
            out.relevant_turns.append(turn)
            metrics.turns_relevant += 1
            out.entities.extend(combined_result.entities)
            out.facts.extend(combined_result.facts)
            out.relationships.extend(combined_result.relationships)
            metrics.entities_extracted += len(combined_result.entities)
            metrics.facts_extracted += len(combined_result.facts)
            metrics.relationships_extracted += len(combined_result.relationships)
        else:
            if combined_result.reason == "heuristic_skip":
                metrics.turns_skipped_heuristic += 1
            else:
                metrics.turns_skipped_llm += 1
            logger.debug(f"Skipping irrelevant turn: {content[:50]}... ({combined_result.reason})")
    metrics.relevance_latency_ms += int((time.perf_counter() - relevance_start) * 1000)

    return out


def _store_conversation_entities(
    store: ConsolidationStore, memory, extracted_entities, entity_map,
    user_id, channel, conv_id, metrics, errors,
) -> int:
    """Resolve extracted entities against existing ones and batch-store the new
    ones. Fills ``entity_map`` (lowercase name -> id) and returns the count."""
    entities_to_store, entities_reused, entity_count = _resolve_and_prepare_entities(
        memory=memory,
        extracted_entities=extracted_entities,
        entity_map=entity_map,
        user_id=user_id,
        channel=channel,
        conv_id=conv_id,
        metrics=metrics,
        errors=errors,
    )

    # Embed new entities at store time so vector_search_entities can see them
    # (consolidation entities historically stored embedding=None, blinding the
    # semantic linking band + --semantic dedupe). Batch call; failure degrades
    # to embedding=None — the entity_linking job's backfill catches those.
    try:
        pending_embed = [e for e in entities_to_store
                         if getattr(e, "embedding", None) is None
                         and hasattr(e, "embedding_text")]
        if pending_embed:
            vectors = memory.embedder.embed(
                [e.embedding_text() for e in pending_embed],
                timeout=_BG_EMBED_TIMEOUT_S,
            )
            for ent, vec in zip(pending_embed, vectors, strict=True):
                ent.embedding = vec
    except Exception as embed_err:
        logger.warning(
            f"Entity batch embed failed for {conv_id} (backfill will retry): {embed_err}"
        )

    # Batch store only the genuinely new entities
    try:
        stored_count = _batch_store_entities(
            store, entities_to_store, conv_id, user_id, channel
        )
        metrics.entities_stored += stored_count
        entity_count = stored_count + entities_reused
    except Exception as e:
        logger.warning(f"Batch entity storage failed for {conv_id}: {e}")
        metrics.storage_errors += 1
        errors.append(f"entity_batch:{conv_id}:{e}")
        entity_count = entities_reused

    return entity_count


async def _store_facts_with_verification(
    store: ConsolidationStore, route, extraction_service, extracted_facts, entity_map,
    user_id, active_channel, conv_id, metrics, errors,
) -> _FactStoreResult:
    """Run the fact pipeline (hash gate → LLM-refine → near and related facts
    → LLM adjudication: a repetition, a contradiction or neither → store) over the
    extracted facts. Returns the stored fact ids plus per-conversation counters.

    ``route(subject) -> (memory, channel)`` selects where each fact is stored: a
    fact's subject (user/agent/third_party) — not the turn it came from — decides
    its channel, so user facts and agent self-knowledge stay separated. All
    channel-scoped checks (dedup, contradiction, entity linking) run against the
    fact's resolved target channel.

    The newest word counts: ``said_at`` is when the message with the fact was said. What was
    replaced or forgotten before then can be said again, and a fact never takes the place of one
    that was said later, in whatever order the messages are read. Without ``said_at`` it is new. A
    known fact that is said again is as new as the message that says so.

    A claim that the user asked to keep (``remember``) becomes a key fact, or marks the known fact that
    it repeats. One that says what the user has had forgotten since is left out, in whatever words the
    check recognizes it; when that check fails, the messages wait."""
    settings = get_settings()
    res = _FactStoreResult()

    # Three-layer verification pipeline: hash gate → semantic gate → LLM adjudication
    # Collect fact IDs for batch DERIVED_FROM relationship creation
    embedder = get_embedder()

    # Batch-embed every valid claim up front — one model call instead of one per
    # fact (a sequential embed_single loop defeats the embedding queue's
    # coalescing entirely). Gates below are untouched: they query *stored* data,
    # so a claim's vector is identical either way. Hash-dup/refined claims get an
    # unused vector — accepted trade for the single call. On batch failure the
    # loop lazily falls back to per-fact embed_single (old error semantics).
    claim_vectors: dict[str, list[float]] = {}
    unique_claims = list(dict.fromkeys(
        c for c in (f.get("claim") for f in extracted_facts) if c
    ))
    if unique_claims:
        try:
            vectors = embedder.embed(unique_claims, timeout=_BG_EMBED_TIMEOUT_S)
            claim_vectors = dict(zip(unique_claims, vectors, strict=True))
        except Exception as e:
            logger.warning(f"Batch claim embed failed for {conv_id}; per-fact fallback: {e}")

    # Per-channel entity maps so a routed fact never links to an entity in another
    # channel. The active channel reuses the conversation's prebuilt map.
    entity_maps: dict[str, dict[str, str]] = {active_channel: entity_map}

    waiting, tried = list(extracted_facts), set()
    for place, fact_dict in enumerate(waiting):
        try:
            # Validate required fields
            claim = fact_dict.get("claim")
            if not claim:
                logger.warning(f"Skipping fact with missing claim: {fact_dict}")
                continue

            # Route by subject (+ specific agent): user/third_party → active channel,
            # agent → that agent's self channel.
            fact_dict.setdefault("subject", "user")
            fact_memory, fact_channel = route(fact_dict)
            fact_entity_map = entity_maps.setdefault(fact_channel, {})
            said_at = fact_dict.get("said_at")
            wanted = str(fact_dict.get("remember")).lower() == "true"
            salience = MARKED if wanted else 0.5

            # The known fact that extraction says this claim refines, if it is in scope, in
            # use and not the newer word.
            refined = None
            refines_id = fact_dict.get("refines_fact_id")
            if refines_id:
                target = fact_memory.semantic.get_fact_by_id(refines_id, user_id) or {}
                if (
                    target.get("channel") in (fact_channel, "_global") and target.get("state") == "in_use"
                    and not store.said_later(refines_id, user_id, said_at)
                ):
                    refined = target
                else:
                    logger.debug(
                        f"refines_fact_id {refines_id} not in scope; "
                        f"falling through to standard pipeline"
                    )

            # === Layer 1a: exact hash duplicate check (no LLM) ===
            known = _known_word_for_word(store, claim, user_id, fact_channel, said_at)
            if known and known["in_use"] and not refined and not store.said_later(known["id"], user_id, said_at):
                # "No longer works there" about a fact in the same words, which the model did not name.
                same = fact_memory.semantic.get_fact_by_id(known["id"], user_id)
                if same and _of_another_time(claim, fact_dict.get("temporal_context"), same):
                    refined, refines_id = same, same["id"]
            if known and not (refined and _of_another_time(claim, fact_dict.get("temporal_context"), refined)):
                store.said_again(known["id"], fact_dict.get("source_turn_id"), user_id, fact_channel)
                if wanted:
                    fact_memory.mark_facts(fact_memory.facts_named(claim))
                res.skipped_duplicates += 1
                metrics.duplicates_skipped += 1
                logger.debug(f"Skipping hash duplicate: {claim[:50]}...")
                continue

            # Embedding needed for what follows; usually pre-batched above.
            # NB: learn_fact re-embeds the claim internally — that second call is
            # a dispatcher-cache hit, so don't "optimize" the cache away.
            claim_embedding = claim_vectors.get(claim)
            if claim_embedding is None:
                claim_embedding = embedder.embed_single(claim)

            seen: list[str] = fact_dict.get("checked") or []

            async def forgotten(
                claim: str = claim, embedding: list[float] = claim_embedding, said_at: datetime | None = said_at, seen: list[str] = seen,
                channel: str = fact_channel,
            ) -> bool:
                """Whether the user has had this forgotten, meanwhile or in another project: a claim about the
                agent goes to its own channel, which all of them share."""
                if not await _says_what_was_forgotten(
                    store, extraction_service, claim, embedding, user_id, channel, metrics, said_at, seen,
                ):
                    return False
                res.skipped_duplicates += 1
                metrics.duplicates_skipped += 1
                logger.debug("Skipping a claim that says what was forgotten")
                return True

            if await forgotten():
                continue

            # === Layer 1b: LLM-supplied refinement ===
            # Supersede directly via the existing PREFER_NEW path and skip the rest of the
            # pipeline.
            if refined:
                _handle_contradiction(
                    fact_memory, store, fact_dict,
                    type('Result', (), {
                        'has_contradiction': True,
                        'contradicting_fact_id': refines_id,
                        'resolution': 'prefer_new',
                        'reason': 'llm_refinement',
                    })(),
                    user_id, fact_channel, salience,
                )
                res.fact_count += 1
                metrics.facts_stored += 1
                metrics.facts_superseded_by_refine += 1
                logger.info(f"Refined fact {refines_id} via llm_refinement: {claim[:50]}...")
                continue

            # 1c. Facts that say nearly the same (no LLM). What becomes of the claim is
            # decided below, by the model.
            near = _nearly_the_same(
                store, claim_embedding, user_id, fact_channel, settings.semantic_duplicate_threshold,
            )

            # === Layer 2: Semantic Search for Contradiction Candidates (no LLM) ===
            verdict = None
            if settings.contradiction_detection_enabled:
                near_ids = {fact["id"] for fact in near}
                candidates = near + [
                    candidate for candidate in _get_contradiction_candidates(
                        store, claim, claim_embedding, fact_dict.get("entity_names", []),
                        user_id, fact_channel,
                        similarity_threshold=settings.contradiction_similarity_threshold,
                        max_candidates=settings.contradiction_max_candidates,
                    ) if candidate["id"] not in near_ids
                ]
                candidates = candidates[:max(len(near), settings.contradiction_max_candidates)]
                metrics.contradiction_candidates_found += len(candidates)

                # === Layer 3: LLM Adjudication (only if candidates found) ===
                if candidates:
                    verdict = await extraction_service.check_contradictions(
                        claim, candidates,
                        new_temporal=fact_dict.get("temporal_context"),
                        new_confidence=fact_dict.get("confidence"),
                    )
                    metrics.contradiction_calls += 1
                    # That took a while.
                    if await forgotten():
                        continue

            # Nearly the same counts as a repetition when the model says so, and when nobody can tell.
            # What the user wants remembered marks the fact that it repeats, and is stored without one.
            repeated = verdict.repeated_fact_id if verdict is not None else None
            if near and (verdict is None or not verdict.success or repeated) and (
                not wanted or (repeated and fact_memory.mark_facts(fact_memory.facts_named(fact_id=repeated)))
            ):
                if repeated:
                    store.said_again(repeated, fact_dict.get("source_turn_id"), user_id, fact_channel)
                res.skipped_duplicates += 1
                metrics.duplicates_skipped += 1
                metrics.semantic_duplicates_skipped += 1
                logger.debug(f"Skipping semantic duplicate: {claim[:50]}...")
                continue

            # An answer that names no fact settles nothing: the new one is stored.
            if verdict is not None and verdict.has_contradiction and verdict.contradicting_fact_id:
                res.contradictions_found += 1
                metrics.contradictions_found += 1
                if store.said_later(verdict.contradicting_fact_id, user_id, said_at):
                    verdict = verdict.model_copy(update={"resolution": "prefer_old"})
                elif wanted and verdict.resolution == "prefer_old":
                    verdict = verdict.model_copy(update={"resolution": "flag_review"})  # the user has just asked for it
                action = _handle_contradiction(fact_memory, store, fact_dict, verdict, user_id, fact_channel, salience)
                if action == "skipped":
                    res.skipped_contradictions += 1
                    continue
                elif action == "superseded":
                    res.fact_count += 1
                    metrics.facts_stored += 1
                    metrics.contradictions_resolved += 1
                    continue

            # Link fact to mentioned entities — batch map → store lookup → stub.
            entity_ids = _resolve_fact_entity_ids(
                fact_memory, store, fact_dict.get("entity_names", []),
                fact_entity_map, user_id, fact_channel, conv_id, metrics,
            )

            fact = fact_memory.learn_fact(
                claim=claim,
                source="extraction",
                confidence=fact_dict.get("confidence", 0.7),
                source_turn_id=fact_dict.get("source_turn_id"),
                entity_ids=entity_ids if entity_ids else None,
                temporal_context=fact_dict.get("temporal_context"),
                salience=salience,
            )
            res.fact_count += 1
            metrics.facts_stored += 1
            res.stored_fact_ids.append(fact.id)

        except Exception as e:
            try:
                if _second_chance(waiting, place, tried):
                    continue
            except _NotAnswering:  # the messages wait; what is stored of them keeps its conversation
                if res.stored_fact_ids:
                    store.link_facts_to_conversation(conv_id, res.stored_fact_ids, user_id=user_id)
                raise
            if isinstance(e, ForgottenCheckFailed):  # nobody could say whether it may be learned
                res.unread[fact_dict.get("source_turn_id")] = str(e)
                continue
            logger.warning(f"Failed to store fact: {e}")
            metrics.storage_errors += 1
            errors.append(f"fact:{conv_id}:{e}")

    return res


def _link_facts_and_relationships(
    store: ConsolidationStore, conv_id, stored_fact_ids, extracted_relationships,
    entity_map, metrics, errors, memory=None, user_id=None, channel=None,
) -> int:
    """Batch-create DERIVED_FROM edges for stored facts and batch-store the
    extracted relationships. Returns the relationship count."""
    # Batch create DERIVED_FROM relationships for all stored facts
    if stored_fact_ids:
        try:
            store.link_facts_to_conversation(conv_id, stored_fact_ids, user_id=user_id)
        except Exception as e:
            logger.warning(f"Batch DERIVED_FROM creation failed: {e}")

    # Batch store relationships using UNWIND (with endpoint recovery)
    try:
        rel_count = _batch_store_relationships(
            store, extracted_relationships, entity_map,
            memory=memory, user_id=user_id, channel=channel, metrics=metrics,
        )
        metrics.relationships_stored += rel_count
    except Exception as e:
        logger.warning(f"Batch relationship storage failed for {conv_id}: {e}")
        metrics.storage_errors += 1
        errors.append(f"relationship_batch:{conv_id}:{e}")
        rel_count = 0

    return rel_count


def _texts_read(turns: list[dict[str, Any]]) -> dict[str, str]:
    """What the sweep read of each turn, by turn id. The store marks a turn only
    while it still holds that text, so one rewritten mid-sweep is read again."""
    return {
        turn["id"]: turn["content"]
        for turn in turns
        if isinstance(turn.get("id"), str) and isinstance(turn.get("content"), str)
    }


def _mark_turns_consolidated(
    store: ConsolidationStore, turn_ids: list[str], prop: str, user_id: str,
    read: dict[str, str] | None = None,
) -> None:
    """Stamp the given turns of `user_id` as consolidated so they are never
    re-consolidated. ``prop`` is ``consolidated`` (user turns) or
    ``self_consolidated`` (assistant turns); `read` is the text that was read of
    each (`_texts_read`). No-op on an empty list.
    """
    if not turn_ids:
        return
    store.mark_turns(turn_ids, prop, user_id=user_id, read=read)


async def _consolidate_user_conversation(
    record, conv_idx, total, store: ConsolidationStore, memory_cache,
    extraction_service, metrics, errors, progress_callback,
) -> None:
    """Consolidate one user conversation: extract → store entities → verify and
    store facts → link relationships → mark consolidated."""
    conv_id = record["conversation_id"]
    user_id = record["user_id"]
    channel = record["channel"]
    turns = record["turns"]

    metrics.conversation_id = conv_id  # Track current conversation
    metrics.user_id = user_id
    metrics.channel = channel

    if progress_callback:
        progress_callback("processing", {
            "conversation": f"{conv_idx + 1} of {total}",
            "conversation_id": conv_id,
            "turns": len(turns),
            **metrics.live_snapshot(),
            "errors_count": len(errors),
        })

    # Get or create memory instance for this user/channel
    cache_key = f"{user_id}:{channel}"
    if cache_key not in memory_cache:
        memory_cache[cache_key] = _get_memory_for_user(user_id, channel)
    memory = memory_cache[cache_key]

    # Roster of agents that participated, so the extractor can attribute facts to
    # specific agents by name (agent_id is the durable key). Register each as a
    # first-class Agent entity in the active channel + its own self-channel so the
    # ABOUT link resolves regardless of where the fact lands.
    agent_id = record.get("agent_id")
    roster = memory.get_conversation_roster(conv_id)
    if roster:
        _ensure_agent_entities(store, memory_cache, user_id, roster)

    # Filter turns by relevance and extract entities/facts. A specialist's report is stored
    # among the user's turns, and nobody said it: it counts as read, with nothing learned.
    reports = [turn["id"] for turn in turns if is_report(turn.get("id"))]
    extracted = await _extract_from_conversation(
        [turn for turn in turns if turn.get("id") not in reports],
        memory, store, extraction_service, user_id, channel,
        conv_id, metrics, errors, roster=roster, default_agent_id=agent_id,
    )
    extracted.processed_turn_ids.extend(reports)
    if extracted.extraction_failed:
        # Said once a conversation, for whoever started the run. Those turns are tried again.
        errors.append(f"extraction:{conv_id}:{extracted.extraction_failed}")

    def _finalize_turns() -> None:
        # Mark every successfully-poured-over turn (relevant or not) so it is
        # never re-consolidated. Called AFTER storage (below) — not before — so a
        # storage-phase exception leaves these turns unmarked and they retry next
        # sweep instead of being skipped with their facts lost. Turns of a *failed*
        # window are already absent from processed_turn_ids and retry regardless.
        # Keep c.consolidated as a coarse "last-touched" marker.
        _mark_turns_consolidated(
            store, extracted.processed_turn_ids, "consolidated", user_id, read=_texts_read(turns),
        )
        if extracted.processed_turn_ids:
            store.mark_conversation_consolidated(conv_id, user_id=user_id)

    if not extracted.relevant_turns:
        logger.debug(f"No relevant turns in conversation {conv_id}, skipping extraction")
        # No storage on this path — safe to mark the poured-over (irrelevant) turns now.
        _finalize_turns()
        return

    logger.debug(
        f"Combined extraction result: {len(extracted.entities)} entities, "
        f"{len(extracted.facts)} facts, {len(extracted.relationships)} relationships"
    )

    # Use lowercase keys for case-insensitive matching with relationships
    entity_map: dict[str, str] = {}  # lowercase_name -> entity_id for relationship linking

    # Prepare entities for batch storage
    storage_start = time.perf_counter()

    if progress_callback:
        progress_callback("storing", {
            "conversation": f"{conv_idx + 1} of {total}",
            "entities": len(extracted.entities),
            "facts": len(extracted.facts),
            "relationships": len(extracted.relationships),
            **metrics.live_snapshot(),
            "errors_count": len(errors),
        })

    entity_count = _store_conversation_entities(
        store, memory, extracted.entities, entity_map,
        user_id, channel, conv_id, metrics, errors,
    )

    # Store facts via AgentMemory interface (three-layer verification pipeline).
    # Route each fact by subject + specific agent: a fact attributed to an agent
    # lands in that agent's self channel, the rest in the active channel. (agent_id
    # and roster were resolved above.)
    route = _make_subject_router(memory_cache, user_id, channel, agent_id)
    times = {turn.get("id"): _said_at(turn) for turn in turns}
    for fact in extracted.facts:
        fact["said_at"] = times.get(fact.get("source_turn_id"))
    fact_result = await _store_facts_with_verification(
        store, route, extraction_service, extracted.facts, entity_map,
        user_id, channel, conv_id, metrics, errors,
    )
    store.drop_what_is_known_again(user_id)
    if fact_result.unread:
        errors.append(f"extraction:{conv_id}:{next(iter(fact_result.unread.values()))}")
        extracted.processed_turn_ids = [
            turn_id for turn_id in extracted.processed_turn_ids if None not in fact_result.unread and turn_id not in fact_result.unread
        ]

    rel_count = _link_facts_and_relationships(
        store, conv_id, fact_result.stored_fact_ids, extracted.relationships,
        entity_map, metrics, errors, memory=memory, user_id=user_id, channel=channel,
    )

    # Track storage latency
    metrics.storage_latency_ms += int((time.perf_counter() - storage_start) * 1000)

    # Log consolidation results
    extras = []
    if fact_result.skipped_duplicates > 0:
        extras.append(f"{fact_result.skipped_duplicates} duplicates")
    if extracted.corrections_applied > 0:
        extras.append(f"{extracted.corrections_applied} corrections")
    if fact_result.contradictions_found > 0:
        extras.append(
            f"{fact_result.contradictions_found} contradictions "
            f"({fact_result.skipped_contradictions} skipped)"
        )
    extras_msg = f" [{', '.join(extras)}]" if extras else ""
    logger.info(
        f"Consolidated conversation {conv_id}: "
        f"{entity_count} entities, {fact_result.fact_count} facts, {rel_count} relationships{extras_msg}"
    )

    # Storage succeeded — now mark the poured-over turns (never re-consolidated).
    # Doing it here, not before storage, means a storage-phase throw leaves them
    # unmarked → retried, so no turn is skipped with its facts unstored.
    _finalize_turns()


async def _consolidate_assistant_conversation(
    record, store: ConsolidationStore, self_memory_cache, extraction_service, metrics, errors,
) -> None:
    """Extract assistant self-knowledge into each producing agent's
    ``_self_{agent_id}`` channel and mark the conversation self-consolidated.

    A conversation can have turns from several agents (delegation, @-mentions,
    Agent Alloy). Each assistant turn is routed by *its own* ``agent_id`` so an
    agent's self-knowledge never bleeds into another agent's channel.
    """
    conv_id = record["conversation_id"]
    user_id = record["user_id"]
    conv_agent_id = record["agent_id"]  # conversation default for legacy turns
    active_channel = record.get("channel", "_default")  # the user's channel
    a_turns = record["turns"]

    # Roster + Agent entities so the extractor can name agents ("I" = the speaker,
    # plus any other agent referenced) and facts link to them.
    roster_memory = _get_or_create_memory(self_memory_cache, user_id, active_channel)
    roster = roster_memory.get_conversation_roster(conv_id)
    if roster:
        _ensure_agent_entities(store, self_memory_cache, user_id, roster)

    # Assistant turns marked ``self_consolidated`` (once), so they never re-process:
    # a deterministic skip (no agent / too short) or a clean extraction; a failed
    # extraction is omitted so the turn retries next sweep.
    processed_ids: list[str] = []
    unread = ""  # why, when an answer was not usable

    def _finalize_turns(turn_ids: list[str]) -> None:
        # Mark the processed assistant turns (never re-consolidated); a failed turn is
        # omitted and retries next sweep. c.self_consolidated is a coarse last-touched
        # marker, no longer the gate.
        _mark_turns_consolidated(
            store, turn_ids, "self_consolidated", user_id, read=_texts_read(a_turns),
        )
        if turn_ids:
            store.mark_conversation_self_consolidated(conv_id, user_id=user_id)

    for turn in a_turns:
        content = turn["content"]
        turn_id = turn.get("id")
        metrics.assistant_turns_total += 1

        # Route this turn by the agent that produced it (the "I"); fall back to the
        # conversation's agent for legacy turns missing per-turn attribution.
        turn_agent_id = turn.get("agent_id") or conv_agent_id
        if not turn_agent_id:
            if turn_id:
                processed_ids.append(turn_id)  # nothing to extract → handled
            continue
        self_channel = f"_self_{turn_agent_id}"
        memory = _get_or_create_memory(
            self_memory_cache, user_id, self_channel, turn_agent_id,
        )
        # agent-subject facts → that agent's self channel; user/third-party facts
        # the agent stated/inferred → the user's active channel.
        route = _make_subject_router(
            self_memory_cache, user_id, active_channel, turn_agent_id,
        )

        # Skip short responses (greetings, acknowledgments)
        if len(content.strip()) < 100:
            if turn_id:
                processed_ids.append(turn_id)  # deterministic skip → handled
            continue

        try:
            self_scope_entities, self_scope_facts = _build_scope_context(
                memory=memory,
                text=content,
                user_id=user_id,
                channel=self_channel,
            )
            result = await extraction_service.check_relevance_and_extract_assistant(
                content,
                source_turn_id=turn_id,
                known_entities=self_scope_entities,
                known_facts=self_scope_facts,
                roster=roster,
                addressed_agent_id=turn_agent_id,
            )
        except Exception as e:
            logger.warning(f"Assistant extraction failed for turn in {conv_id}: {e}")
            errors.append(f"assistant_extraction:{conv_id}:{e}")
            continue  # leave unmarked → retries next sweep

        if not result.success:
            unread = result.error or "no usable answer"
            continue  # leave unmarked → retries next sweep

        if result.is_relevant:
            try:
                # Whenever it was forgotten: it may be in the answer that confirms it.
                await _leave_out_what_was_forgotten(memory, store, extraction_service, result, user_id, active_channel, metrics)
            except ForgottenCheckFailed as e:
                unread = str(e)
                continue  # leave unmarked → retries next sweep

        # Extracted cleanly → this assistant turn is poured over exactly once.
        if turn_id:
            processed_ids.append(turn_id)

        if not result.is_relevant:
            continue

        metrics.assistant_turns_relevant += 1
        metrics.assistant_entities_extracted += len(result.entities)
        metrics.assistant_facts_extracted += len(result.facts)

        # Resolve entities against the self-channel store before storing
        entity_map: dict[str, str] = {}
        entities_to_store, _reused, _ = _resolve_and_prepare_entities(
            memory=memory,
            extracted_entities=result.entities,
            entity_map=entity_map,
            user_id=user_id,
            channel=self_channel,
            conv_id=conv_id,
            metrics=metrics,
            errors=errors,
        )

        if entities_to_store:
            try:
                _batch_store_entities(
                    store, entities_to_store, conv_id, user_id, self_channel,
                )
            except Exception as e:
                logger.warning(f"Self-extraction entity storage failed: {e}")
                errors.append(f"self_entity:{conv_id}:{e}")

        # Store facts with self_extraction source. Per-channel entity maps keep a
        # routed user-subject fact from linking to a self-channel entity.
        # Self-fact embeds happen inside learn_fact per fact; pre-warm the
        # dispatcher cache with one batched call so those become cache hits.
        # Guarded: with the cache disabled this would be pure double compute.
        claims = [c for c in (f.get("claim") for f in result.facts) if c]
        if claims and get_settings().embedding_cache_enabled:
            try:
                memory.embedder.embed(claims, timeout=_BG_EMBED_TIMEOUT_S)
            except Exception:
                pass  # cache warm only — learn_fact embeds lazily either way

        entity_maps: dict[str, dict[str, str]] = {self_channel: entity_map}
        waiting, tried = list(result.facts), set()
        for place, fact_dict in enumerate(waiting):
            claim = fact_dict.get("claim")
            if not claim:
                continue

            # Route by subject (+ specific agent); default "agent" for the assistant
            # extractor (the speaking agent).
            fact_dict.setdefault("subject", "agent")
            fact_memory, fact_channel = route(fact_dict)
            fact_entity_map = entity_maps.setdefault(fact_channel, {})

            known = _known_word_for_word(store, claim, user_id, fact_channel)
            if known and known["in_use"]:
                continue

            try:
                # No agent brings back what the user has had forgotten, whenever it says it: it may be
                # in the answer that confirms the forgetting.
                if known or await _says_what_was_forgotten(
                    store, extraction_service, claim, memory.embedder.embed_single(claim), user_id, fact_channel, metrics,
                    seen=fact_dict.get("checked"),
                ):
                    continue

                entity_ids = _resolve_fact_entity_ids(
                    fact_memory, store, fact_dict.get("entity_names", []),
                    fact_entity_map, user_id, fact_channel, conv_id, metrics,
                )
                fact_memory.learn_fact(
                    claim=claim,
                    source="self_extraction",
                    confidence=fact_dict.get("confidence", 0.7),
                    source_turn_id=fact_dict.get("source_turn_id"),
                    entity_ids=entity_ids if entity_ids else None,
                )
                metrics.assistant_facts_stored += 1
            except Exception as e:
                try:
                    if _second_chance(waiting, place, tried):
                        continue
                except _NotAnswering:  # this message and those after it wait
                    _finalize_turns([done for done in processed_ids if done != turn_id])
                    raise
                if isinstance(e, ForgottenCheckFailed):  # nobody could say whether it may be learned: this message waits
                    unread, processed_ids = str(e), [done for done in processed_ids if done != turn_id]
                    continue
                logger.warning(f"Self-extraction fact storage failed: {e}")
                errors.append(f"self_fact:{conv_id}:{e}")

        # Store relationships (with endpoint recovery in the self channel)
        if result.relationships:
            try:
                _batch_store_relationships(
                    store, result.relationships, entity_map,
                    memory=memory, user_id=user_id, channel=self_channel,
                    metrics=metrics,
                )
            except Exception as e:
                logger.warning(f"Self-extraction relationship storage failed: {e}")

    if unread:
        errors.append(f"assistant_extraction:{conv_id}:{unread}")
    _finalize_turns(processed_ids)


def _set_aside(record: Any, error: Exception, metrics: ConsolidationMetrics, errors: list[str]) -> None:
    """A conversation that could not be read: its turns stay unread and are tried again by the
    next sweep, and the conversations after it do not wait for it."""
    conv_id = record["conversation_id"]
    logger.exception(f"Consolidation of conversation {conv_id} failed; the sweep goes on with the next one")
    metrics.storage_errors += 1
    errors.append(f"conversation:{conv_id}:{error}")


def _require_embedder() -> None:
    """Raise `_NotAnswering` when the embedder makes no vector that the store takes. Without one
    no fact can be stored, so nothing is read either: the messages wait, and no model call is
    made for nothing."""
    from ..memory.backend import cross_user_store

    try:
        made = len(get_embedder().embed([_probe_text()], timeout=_BG_EMBED_TIMEOUT_S)[0])
    except Exception as e:
        raise _NotAnswering(f"The embedding model does not answer, so the messages wait: {e!r}") from e
    size = cross_user_store().turn_vector_size()
    if size is not None and made != size:
        raise _NotAnswering(
            f"The embedding model makes vectors of {made} values and the store has {size}, so the messages wait"
        )


def _second_chance(facts: list[dict[str, Any]], place: int, tried: set[int]) -> bool:
    """After a failure to store the fact at `place`: put it in line once more, and say whether.
    A short silence is over by then; what fails twice fails for its own sake. Raises when the
    embedder is silent: then the messages wait."""
    _require_embedder()
    if id(facts[place]) in tried:
        return False
    tried.add(id(facts[place]))
    facts.insert(place + 1, facts[place])
    return True


def _learning_is_off() -> dict[str, Any] | None:
    """What a job that learns from chats returns while the user has learning off
    (``extraction_enabled``), else None. What it would have read waits: messages stay
    unread and candidates pending, and are learned from when it is on again."""
    if get_settings().extraction_enabled:
        return None
    logger.debug("Learning from chats is off")
    return {"items_processed": 0, "skipped": "disabled"}


async def consolidate_episodic_to_semantic(
    progress_callback: Callable | None = None,
    only_conversation_id: str | None = None,
) -> dict[str, Any]:
    """
    Extract entities, facts, and relationships from recent episodic memory
    and store in semantic memory using the AgentMemory interface.

    Thin coordinator over the ``_consolidate_*`` helpers above: it discovers
    pending conversations, runs the user-turn pipeline (Phase 1) and the
    assistant self-knowledge pipeline (Phase 2), then finalizes metrics.

    Args:
        progress_callback: Optional callback(stage, details) for progress reporting.
        only_conversation_id: If set, restrict both phases to this one conversation:
            no other conversation is consolidated. What is extracted from it is still
            checked against the user's existing facts, so a correction or a
            contradiction in it can supersede one of them. Used by the
            ``debug_attribution`` harness, under a throwaway user, for a fast single run.

    Returns:
        Dictionary with consolidation metrics
    """
    from ..memory.backend import consolidation_store
    from ..memory.backend import cross_user_store

    if off := _learning_is_off():
        return off

    job_start = time.perf_counter()
    job_id = str(uuid4())[:8]

    # Cache memory instances per user to avoid repeated initialization
    memory_cache: dict[str, AgentMemory] = {}

    # Aggregated metrics across all conversations
    metrics = ConsolidationMetrics(
        job_id=job_id,
        started_at=datetime.now(UTC),
    )
    errors: list[str] = []
    read = 0
    failure: Exception | None = None

    async def read_each(records: list[Any], consolidate: Callable[[int, Any], Awaitable[None]]) -> None:
        """Read the conversations one after the other. One that fails is set aside. When the
        embedder is silent, before the first or in the middle, the rest waits as well."""
        nonlocal read, failure
        if not records or isinstance(failure, _NotAnswering):
            return
        try:
            _require_embedder()
            for i, record in enumerate(records):
                try:
                    await consolidate(i, record)
                    read += 1
                except _NotAnswering:
                    raise
                except Exception as e:
                    failure = e
                    _set_aside(record, e, metrics, errors)
                    _require_embedder()
        except _NotAnswering as e:
            failure = e
            logger.warning(str(e))
            errors.append(f"embedder:{e}")

    # =========================================================================
    # Phase 1: User-turn consolidation into semantic memory
    # =========================================================================
    with consolidation_store() as store:
        records, total_conversations = _fetch_pending_conversations(only_conversation_id)

        if progress_callback:
            progress_callback("discovery", {
                "conversations_found": len(records),
                "total_conversations": total_conversations,
            })

        extraction_service = get_extraction_service()
        await read_each(records, lambda conv_idx, record: _consolidate_user_conversation(
            record, conv_idx, len(records), store,
            memory_cache, extraction_service, metrics, errors,
            progress_callback,
        ))

    # Refresh the cached cross-conversation recap for each user/channel we just
    # consolidated, so recall_user_history has a warm summary to surface. Best
    # effort — never let a recap failure abort consolidation.
    from ..config import get_settings as _get_mem_settings
    if getattr(_get_mem_settings(), "user_recap_enabled", True):
        from ..recap import build_and_cache_user_recap
        for cache_key, mem in list(memory_cache.items()):
            try:
                await build_and_cache_user_recap(mem)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"User recap refresh skipped for {cache_key}: {e}")

    # Clean up memory cache to release resources
    memory_cache.clear()

    # =========================================================================
    # Phase 2: Assistant self-knowledge extraction
    # Extract knowledge from assistant turns into per-agent _self_ channels
    # =========================================================================
    self_memory_cache: dict[str, AgentMemory] = {}

    with consolidation_store() as store:
        # Turn-level idempotency (assistant self-knowledge): only assistant turns
        # not yet marked ``t.self_consolidated``; collect only those. Discovery
        # spans every user, so it reads through CrossUserStore.
        assistant_records = _outside_extracts(
            cross_user_store().pending_assistant_conversations(only_conversation_id))
        logger.info(f"Self-extraction: {len(assistant_records)} conversations with assistant turns")

        extraction_service = get_extraction_service()
        await read_each(assistant_records, lambda _, record: _consolidate_assistant_conversation(
            record, store, self_memory_cache, extraction_service, metrics, errors,
        ))

        if assistant_records:
            logger.info(
                f"Self-extraction complete: {metrics.assistant_turns_relevant} relevant "
                f"of {metrics.assistant_turns_total} turns, "
                f"{metrics.assistant_facts_stored} facts stored"
            )

    self_memory_cache.clear()

    # Finalize metrics
    metrics.completed_at = datetime.now(UTC)
    metrics.total_latency_ms = int((time.perf_counter() - job_start) * 1000)
    metrics.total_llm_calls = (
        metrics.relevance_calls + metrics.correction_calls +
        metrics.extraction_calls + metrics.contradiction_calls
    )
    metrics.errors = errors

    if progress_callback:
        progress_callback("complete", {
            "entities_stored": metrics.entities_stored,
            "facts_stored": metrics.facts_stored,
            "relationships_stored": metrics.relationships_stored,
            "relationships_dropped": metrics.relationships_dropped,
            "conversations_processed": len(records),
            "duration_ms": metrics.total_latency_ms,
            **metrics.live_snapshot(),
            "errors_count": len(errors),
        })

    # Log summary
    metrics.log_summary()

    if errors:
        logger.warning(f"Consolidation had {len(errors)} errors: {errors[:5]}")
    if failure is not None and not read:
        raise failure  # not one conversation could be read: the store's failure or a model's

    return {
        "items_processed": metrics.turns_total,
        "entities": metrics.entities_stored,
        "facts": metrics.facts_stored,
        "relationships": metrics.relationships_stored,
        "relationships_extracted": metrics.relationships_extracted,
        "relationships_dropped": metrics.relationships_dropped,
        "relationship_drop_rate": metrics.relationship_drop_rate,
        "relationship_yield": metrics.relationship_yield,
        "metrics": metrics.to_dict(),
        "errors": errors
    }


def detect_patterns() -> dict[str, Any]:
    """
    Analyze successful conversations to extract procedural patterns.

    Returns:
        Dictionary with pattern detection metrics
    """
    from ..memory.backend import cross_user_store

    if off := _learning_is_off():
        return off

    patterns_extracted = 0
    store = cross_user_store()

    # Conversations with successful outcomes whose pattern isn't extracted yet (≤20).
    records = store.successful_conversations_without_patterns()

    embedder = get_embedder()

    # Embed every strategy description in one batched call instead of one embed
    # per record.
    descs = [
        f"Use {', '.join(r['tools'])} for {r.get('task_type') or 'general'} tasks"
        for r in records
    ]
    embeddings = embedder.embed(descs, timeout=_BG_EMBED_TIMEOUT_S) if records else []

    failure: Exception | None = None
    for record, strategy_desc, embedding in zip(records, descs, embeddings, strict=True):
        conv_id = record["conversation_id"]
        tools = record["tools"]
        task_type = record.get("task_type") or "general"

        try:
            store.record_pattern_success(
                task_type, tools, strategy_desc, embedding, conv_id, user_id=record.get("user_id"),
            )
        except Exception as e:  # noqa: BLE001 — one conversation must not keep the rest waiting
            # It stays unmarked and is read again next run; the others go on.
            failure = e
            logger.warning(f"Pattern from {conv_id} not recorded: {e}")
            continue

        patterns_extracted += 1
        logger.info(f"Extracted pattern from {conv_id}: {tools}")

    if failure is not None and not patterns_extracted:
        raise failure  # nothing was recorded at all: the store's failure, not one conversation's

    return {"items_processed": patterns_extracted}


def _derive_procedure_scope(signal: str, channel: str | None, agent_id: str | None) -> str:
    """Channel a distilled Procedure should live in.

    An implicit *correction* aimed at a specific agent routes to that agent's
    ``_self_{agent_id}`` (reusing the subject-channel convention) so it doesn't
    leak to other agents via a shared channel. An explicit user *rule* is a
    standing preference that should apply across the channel, so it inherits the
    candidate's channel (often ``_global``).
    """
    if signal == "correction" and agent_id:
        return _resolve_subject_channel("agent", channel or "_global", agent_id)
    return channel or "_global"


def _resolve_user_for_conversation(conversation_id: Any) -> str | None:
    """Whose a conversation's candidates are: its owner, or None when nobody can be named.

    Every row has an owner, so nobody can be named only when no user holds the
    conversation any more, or when two users hold one with that id. A lookup that
    fails raises: the caller leaves the candidates for a later run.
    """
    from ..memory.backend import cross_user_store

    return cross_user_store().owner_of_conversation(str(conversation_id)) or None


async def distill_procedures(progress_callback: Callable | None = None) -> dict[str, Any]:
    """Distill pending ``procedure_candidates`` into scoped Procedures (Loop 2).

    Reads high-signal candidates (corrections/steers + explicit user rules), drops
    what a competent agent already does by default (baseline-deviation, signal-aware),
    and distills the survivors into durable, scoped Procedure nodes — strengthening a
    near-duplicate instead of creating a duplicate. The dedupe-on-write step makes a
    re-run after a mid-job crash converge rather than double-create (the Procedure
    write and the candidate mark are not one transaction).

    A candidate is its conversation's owner's: the staging table keeps no owner, so
    the store is asked, before anything reaches the model. Two users' candidates in
    one scope are distilled apart. Candidates nobody can be named for are discarded
    and counted as ``unowned``; where the lookup itself failed they stay pending.
    """
    from ..memory.backend import procedural_memory

    if off := _learning_is_off():
        return off

    procedural = procedural_memory()
    extraction_service = get_extraction_service()
    settings = get_settings()
    dedupe_threshold = settings.procedural_dedupe_threshold
    batch_limit = settings.procedural_distill_batch_limit

    created = 0
    reinforced = 0
    discarded = 0
    errors: list[str] = []

    with get_postgres_session() as pg:
        from sqlalchemy import text as _sa_text
        rows = pg.execute(
            _sa_text(
                """
            SELECT id, conversation_id, signal, content, channel, agent_id
            FROM procedure_candidates
            WHERE status = 'pending'
            ORDER BY channel, agent_id, id
            LIMIT :lim
        """
            ),
            {"lim": batch_limit},
        ).fetchall()

    if not rows:
        return {
            "items_processed": 0,
            "procedures_created": 0,
            "procedures_reinforced": 0,
            "discarded": 0,
        }

    # Whose each candidate is, asked once a conversation.
    owner_of: dict[str, str | None] = {}
    unanswered: set[str] = set()
    for conversation in dict.fromkeys(str(r.conversation_id) for r in rows):
        try:
            owner_of[conversation] = _resolve_user_for_conversation(conversation)
        except Exception as e:  # noqa: BLE001 — a later run finds the store answering again
            unanswered.add(conversation)
            errors.append(f"owner[{conversation}]: {e}")

    # Group candidates by whose they are and the scope (channel) their procedure will live in.
    groups: dict[tuple[str, str], list[Any]] = {}
    unowned: list[int] = []
    for r in rows:
        conversation = str(r.conversation_id)
        if conversation in unanswered:
            continue  # left pending
        owner = owner_of[conversation]
        if owner is None:
            unowned.append(int(r.id))
            continue
        scope = _derive_procedure_scope(r.signal, r.channel, r.agent_id)
        groups.setdefault((owner, scope), []).append(r)

    if unowned:
        # Nothing will name their owner later, so they are not left to be read every run.
        procedural.mark_candidates(unowned, "discarded")
        logger.warning(f"Procedure distillation: {len(unowned)} candidates discarded, no owner can be named")

    if progress_callback:
        progress_callback("discovery", {"candidates": len(rows), "scopes": len(groups)})

    for (user_id, scope), cands in groups.items():
        cand_ids = [int(c.id) for c in cands]
        batch = [{"signal": c.signal, "content": c.content} for c in cands]
        signals = sorted({c.signal for c in cands if c.signal})

        try:
            result = await extraction_service.distill_procedure(batch, scope)
        except Exception as e:  # noqa: BLE001
            errors.append(f"distill[{scope}]: {e}")
            continue

        if not result.success:
            # Transient provider issue — leave candidates pending so a later run retries.
            errors.append(f"distill[{scope}]: {result.error}")
            continue

        if not result.keep:
            procedural.mark_candidates(cand_ids, "discarded")
            discarded += len(cand_ids)
            continue

        evidence = [f"cand:{cid}" for cid in cand_ids] + [
            f"conv:{c.conversation_id}" for c in cands
        ]
        conv_ids = list({str(c.conversation_id) for c in cands})
        agent_id = next((c.agent_id for c in cands if c.agent_id), None)

        try:
            # Dedupe-on-write: a cosine-similar existing procedure in scope is
            # strengthened instead of duplicated.
            existing = procedural.find_procedures(
                f"{result.trigger}\n{result.body}",
                channels=[scope],
                top_k=1,
                min_score=dedupe_threshold,
                user_id=user_id,
            )
            if existing and procedural.reinforce_procedure(
                existing[0].id,
                evidence_refs=evidence,
                signal_kinds=signals,
                channel=scope,
                user_id=user_id,
            ):
                reinforced += 1
                procedural.mark_candidates(cand_ids, "distilled", distilled_into=existing[0].id)
            else:
                proc = procedural.learn_procedure(
                    trigger=result.trigger,
                    body=result.body,
                    rationale=result.rationale,
                    channel=scope,
                    agent_id=agent_id,
                    signal_kinds=signals,
                    evidence_refs=evidence,
                    conversation_ids=conv_ids,
                    user_id=user_id,
                )
                created += 1
                procedural.mark_candidates(cand_ids, "distilled", distilled_into=proc.id)
        except Exception as e:  # noqa: BLE001
            errors.append(f"write[{scope}]: {e}")
            continue

    logger.info(
        f"Procedure distillation: {created} created, {reinforced} reinforced, "
        f"{discarded} discarded from {len(rows)} candidates"
    )
    return {
        "items_processed": len(rows),
        "procedures_created": created,
        "procedures_reinforced": reinforced,
        "discarded": discarded,
        "unowned": len(unowned),
        "errors": errors,
    }


def apply_memory_decay() -> dict[str, Any]:
    """
    Apply time-based decay to memory salience scores.

    Returns:
        Dictionary with decay metrics
    """
    from ..memory.backend import cross_user_store

    decay_rate = get_settings().salience_decay_rate

    # Facts decay more slowly than entities: the square root of the entity rate.
    entities_decayed, facts_decayed = cross_user_store().decay_salience(
        decay_rate, decay_rate ** 0.5,
    )
    logger.info(f"Decayed {entities_decayed} entities")
    logger.info(f"Decayed {facts_decayed} facts")

    return {
        "items_processed": entities_decayed + facts_decayed,
        "entities_decayed": entities_decayed,
        "facts_decayed": facts_decayed
    }


def promote_to_global() -> dict[str, Any]:
    """
    Promote high-quality facts/entities from project channels to _global.

    Criteria (all three must be met for entities):
    - Salience >= promotion_min_confidence
    - Access count >= promotion_min_access_count
    - Referenced in >= promotion_min_conversations conversations

    For facts:
    - Confidence >= promotion_min_confidence
    - Access count >= promotion_min_access_count

    Returns:
        Dictionary with promotion results
    """
    from ..audit import MemoryAuditLogger
    from ..memory.backend import cross_user_store

    settings = get_settings()
    min_confidence = settings.promotion_min_confidence
    min_access = settings.promotion_min_access_count
    min_conversations = settings.promotion_min_conversations

    entities_promoted = 0
    facts_promoted = 0
    entities_updated = 0
    facts_updated = 0
    errors: list[str] = []

    audit_logger = MemoryAuditLogger(settings)
    store = cross_user_store()

    # Find entities meeting promotion criteria
    for record in store.promotable_entities(min_confidence, min_access, min_conversations):
        entity_name = record["name"]
        source_channel = record["source_channel"]
        owner = record.get("user_id")

        try:
            # Check if entity already exists in _global
            existing = store.global_entity_named(entity_name, user_id=owner)

            if existing:
                # Update salience if higher
                if record["salience"] > existing["salience"]:
                    store.raise_promoted_entity(
                        existing["id"], record["salience"], source_channel, user_id=owner,
                    )
                    entities_updated += 1
            else:
                # Create new entity in _global
                new_id = str(uuid4())
                store.create_global_entity(
                    new_id, entity_name, record["type"], record["description"],
                    record["salience"], source_channel, user_id=owner, source_id=record["id"],
                )
                entities_promoted += 1

                # Log promotion
                audit_logger.log_promotion(
                    source_channel=source_channel,
                    promoted_ids=[new_id],
                    promoted_type="entity",
                    confidence=float(record["salience"]),
                    access_count=int(record["access_count"]),
                    conversation_count=int(record["conv_count"]),
                )

        except Exception as e:
            logger.warning(f"Failed to promote entity {entity_name}: {e}")
            errors.append(f"entity:{entity_name}:{e}")

    # Find facts meeting promotion criteria
    for record in store.promotable_facts(min_confidence, min_access):
        claim = record["claim"]
        source_channel = record["source_channel"]
        owner = record.get("user_id")

        try:
            # Check if fact already exists in _global (by claim text)
            existing = store.global_fact_with_claim(claim, user_id=owner)

            if existing:
                # Update confidence if higher
                if record["confidence"] > existing["confidence"]:
                    store.raise_promoted_fact(
                        existing["id"], record["confidence"], source_channel, user_id=owner,
                    )
                    facts_updated += 1
            elif not store.out_of_use_since(record["id"], record["said_at"], user_id=owner):
                # Create new fact in _global
                new_id = str(uuid4())
                store.create_global_fact(
                    new_id, claim, record["confidence"], record["source"], source_channel,
                    user_id=owner, source_id=record["id"],
                )
                facts_promoted += 1

                # Log promotion
                audit_logger.log_promotion(
                    source_channel=source_channel,
                    promoted_ids=[new_id],
                    promoted_type="fact",
                    confidence=float(record["confidence"]),
                    access_count=int(record["access_count"]),
                    conversation_count=0,  # Facts don't track conversation count
                )

        except Exception as e:
            logger.warning(f"Failed to promote fact: {e}")
            errors.append(f"fact:{claim[:50]}:{e}")

    total_promoted = entities_promoted + facts_promoted
    total_updated = entities_updated + facts_updated

    if total_promoted > 0 or total_updated > 0:
        logger.info(
            f"Promotion complete: {entities_promoted} entities promoted, "
            f"{facts_promoted} facts promoted, {entities_updated} entities updated, "
            f"{facts_updated} facts updated"
        )

    if errors:
        logger.warning(f"Promotion had {len(errors)} errors: {errors[:5]}")

    return {
        "items_processed": total_promoted + total_updated,
        "entities_promoted": entities_promoted,
        "facts_promoted": facts_promoted,
        "entities_updated": entities_updated,
        "facts_updated": facts_updated,
        "errors": errors
    }


def cleanup_old_memories() -> dict[str, Any]:
    """Archive or delete old, low-salience memories."""
    from ..memory.backend import cross_user_store

    retention_days = get_settings().episodic_retention_days

    # Archive old episodic memories, then delete very low salience orphan entities.
    archived_count, deleted_count = cross_user_store().archive_and_prune(retention_days)
    logger.info(f"Archived {archived_count} old conversations")
    logger.info(f"Cleaned up {deleted_count} low-salience orphan entities")

    return {
        "archived_conversations": archived_count,
        "deleted_entities": deleted_count,
    }


def reset_consolidation(delete_memories: bool = False) -> dict[str, Any]:
    """
    Reset consolidation timestamps for all conversations.

    This allows all conversations to be reprocessed by the consolidation job.
    Useful when extraction logic has changed or to rebuild semantic memory.

    Args:
        delete_memories: If True, also delete all entities, facts, and relationships
                        (but keep turns/conversations for their embeddings, and what
                        the user has had forgotten, so that it is not learned again)

    Returns:
        Dictionary with reset metrics
    """
    from ..memory.backend import cross_user_store

    store = cross_user_store()
    memories_deleted = 0

    # Clears the conversation-level markers and the turn-level ones (the real gate),
    # so the next sweep re-consolidates every turn.
    reset_count = store.reset_consolidation_markers()

    if delete_memories:
        facts_deleted, entities_deleted, strategies_deleted = store.delete_semantic_memories()
        memories_deleted = facts_deleted + entities_deleted + strategies_deleted
        logger.info(
            f"Deleted memories: {facts_deleted} facts, {entities_deleted} entities, "
            f"{strategies_deleted} strategies"
        )

    logger.info(f"Reset consolidation for {reset_count} conversations")

    return {
        "conversations_reset": reset_count,
        "memories_deleted": memories_deleted if delete_memories else None,
        "success": True
    }


def trigger_reflection(
    conversation_id: str,
    user_id: str,
    outcome: dict[str, Any]
) -> None:
    """
    Trigger reflection job for a conversation.
    Adds to Redis queue for async processing.

    Args:
        conversation_id: Conversation ID
        user_id: User ID
        outcome: Outcome dictionary
    """
    redis = RedisConnection.get_client()

    job_data = {
        "conversation_id": conversation_id,
        "user_id": user_id,
        "outcome": outcome,
        "triggered_at": datetime.now(UTC).isoformat()
    }

    redis.xadd("reflection_jobs", {"data": json.dumps(job_data)})
    logger.info(f"Queued reflection for conversation {conversation_id}")


def manage_audit_partitions() -> dict[str, Any]:
    """
    Manage audit log partitions with the schema's own functions.

    Two steps, each in a transaction of its own, so a failure in one cannot undo
    the other:

    - create: makes the partition of every day from today through
      ``audit_partition_ahead_days`` ahead that has none
      (``create_audit_partition``); ``partitions_created`` counts the days that
      had none. A negative look-ahead counts as 0: today's partition is kept
      whatever the setting says.
    - drop: drops the partitions older than ``audit_retention_days``
      (``drop_old_audit_partitions``); ``partitions_dropped`` is the count it
      returns. A negative retention drops nothing and is reported: its cutoff
      would lie in the future.

    Days are whole dates counted from the database's ``CURRENT_DATE`` (today in
    the session's time zone), as in the schema's functions, not from this
    process's clock. A step that fails is logged, recorded in ``errors``
    (``create:…`` or ``drop:…``), and the other step still runs.

    Returns:
        Dictionary with partition management results
    """
    from sqlalchemy import text

    settings = get_settings()
    retention_days = settings.audit_retention_days
    ahead_days = max(0, settings.audit_partition_ahead_days)

    partitions_created = 0
    partitions_dropped = 0
    errors: list[str] = []

    # CURRENT_DATE is fixed for a transaction, so both statements see the same days.
    try:
        with get_postgres_session() as session:
            missing = session.execute(text("""
                SELECT count(*)
                FROM generate_series(0, CAST(:ahead AS integer)) AS day_offset(n)
                WHERE to_regclass('public.memory_audit_log_' || to_char(CURRENT_DATE + n, 'YYYYMMDD')) IS NULL
            """), {"ahead": ahead_days}).scalar()
            session.execute(text("""
                SELECT create_audit_partition(CURRENT_DATE + n)
                FROM generate_series(0, CAST(:ahead AS integer)) AS day_offset(n)
            """), {"ahead": ahead_days})
        # Counted once the transaction has committed.
        partitions_created = int(missing or 0)
    except Exception as e:
        logger.warning(f"Failed to create audit partitions: {e}")
        errors.append(f"create:{e}")

    if retention_days < 0:
        logger.warning(f"audit_retention_days is negative ({retention_days}): no audit partition is dropped")
        errors.append(f"drop:audit_retention_days is negative ({retention_days})")
    else:
        try:
            with get_postgres_session() as session:
                dropped = session.execute(
                    text("SELECT drop_old_audit_partitions(CAST(:days AS integer))"),
                    {"days": retention_days},
                ).scalar()
            partitions_dropped = int(dropped or 0)
        except Exception as e:
            logger.warning(f"Failed to drop old audit partitions: {e}")
            errors.append(f"drop:{e}")

    logger.info(
        f"Audit partition management: created={partitions_created}, "
        f"dropped={partitions_dropped}, errors={len(errors)}"
    )

    return {
        "items_processed": partitions_created + partitions_dropped,
        "partitions_created": partitions_created,
        "partitions_dropped": partitions_dropped,
        "errors": errors
    }


# Tokens that lead third-person claims ("User works at…") or carry no entity weight;
# excluded from the n-gram candidates so they never spuriously match an entity name.
_BACKFILL_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "is", "are", "was", "were", "be", "has", "have", "had", "does", "do", "did",
    "user", "agent", "their", "they", "it", "this", "that", "his", "her",
})


def _slug(text: str) -> str:
    """Lowercased, non-alphanumerics stripped — mirrors find_entity_by_name_or_alias."""
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _build_entity_index(user_id: str, channel: str) -> dict[str, str]:
    """Map name/alias (lowercased) and slug → entity id for a (user, channel) scope.

    Scoped to ``channel`` + ``_global`` and ranked by salience so a name shared by
    two entities resolves to the more salient one (mirrors the live resolver's
    ordering). Built once per channel and reused across that channel's facts.

    One word names a person only where it is written with a capital, so it is a key as it
    is written: "the user will call" is not about Will.
    """
    from ..memory.backend import semantic_memory

    # Ascending salience so higher-salience entries overwrite lower ones on key collision.
    index: dict[str, str] = {}
    for r in semantic_memory().entity_name_rows(user_id, channel):
        names = [r["name"], *(r["aliases"] or [])]
        person = str(r.get("type") or "").lower() == "person"
        for nm in names:
            if not nm:
                continue
            if person and len(nm.split()) == 1:
                index[nm[0].upper() + nm[1:]] = r["id"]
                continue
            index[nm.lower()] = r["id"]
            slug = _slug(nm)
            if slug:
                index[slug] = r["id"]
    return index


def _claim_entity_candidates(claim: str, max_ngram: int) -> list[str]:
    """Contiguous 1..max_ngram-word n-grams from a claim, for entity-name matching.

    Punctuation is stripped per word; stopwords are dropped from the unigrams but
    kept inside multi-word grams (e.g. "Bank of America"). Returns deduped candidates
    as they are written, longest first, so the most specific match wins.
    """
    words = [w.strip(".,;:!?\"'()[]{}").strip() for w in claim.split()]
    words = [w for w in words if w]
    candidates: list[str] = []
    seen: set = set()
    for n in range(min(max_ngram, len(words)), 0, -1):
        for i in range(len(words) - n + 1):
            gram = " ".join(words[i:i + n])
            low = gram.lower()
            same = gram if n == 1 else low  # "will" and "Will" can be two things
            if same in seen:
                continue
            # Drop a lone stopword / too-short unigram; keep multi-word grams.
            if n == 1 and (low in _BACKFILL_STOPWORDS or len(low) < 3):
                continue
            seen.add(same)
            candidates.append(gram)
    return candidates


def _backfill_entity_embeddings(limit: int) -> int:
    """Embed entities stored with ``embedding IS NULL`` (bounded batch).

    Consolidation historically stored entities without embeddings, blinding
    `vector_search_entities` (and thus the §2.10 semantic band + `--semantic`
    dedupe) to them. The live path now embeds at store time; this self-healing
    sweep converges the backlog. Returns the number embedded.
    """
    from ..memory.backend import cross_user_store

    store = cross_user_store()
    rows = store.entities_missing_embeddings(limit)
    if not rows:
        return 0
    texts = [Entity.compute_embedding_text(r["name"], r["description"], r["type"])
             for r in rows]
    vectors = get_embedder().embed(texts)
    store.set_entity_embeddings([
        {"id": r["id"], "user_id": r.get("user_id"), "embedding": v}
        for r, v in zip(rows, vectors, strict=True)
    ])
    return len(rows)


# The turn backfill: how many turns one run may embed, how many go into one
# request, and how long a request may take. A turn's text can be long and the
# embedder serves one request at a time, so the requests are small (a chat turn's
# own request waits behind one of them at most) and the wait is a background
# job's, not a chat turn's.
_TURN_EMBED_LIMIT = 200
_TURN_EMBED_CHUNK = 16
_TURN_EMBED_TIMEOUT_S = 120.0
# The probe: what the embedder is asked for, before and after the texts it refused
# are asked for again, to tell a text it cannot take from an embedder that is not
# answering. Each probe carries a token of its own, so it is never a text the
# embedder's cache holds (``EmbeddingDispatcher`` serves a repeated text from its
# cache without asking the model): every probe is answered by the model itself.
_TURN_EMBED_PROBE = "A short note"


def _probe_text() -> str:
    return f"{_TURN_EMBED_PROBE} {uuid4().hex}."


# How many texts asked for alone may fail in a row, each in a way that says
# nothing of the text, before the embedder is probed: unanswered, the pass ends;
# answered, the row starts again. A text served, or refused as a text, breaks the
# row. However the row goes, this many passed-over texts with no text served
# between them end the pass.
_TURN_EMBED_SILENT_ROW = 3
_TURN_EMBED_PASSED_OVER_CAP = _TURN_EMBED_CHUNK


class _NotAnswering(Exception):
    """The embedder is not answering: the pass ends, and nothing is marked."""


def _is_timeout(error: BaseException) -> bool:
    """Whether a failure is a request not answered in time, whatever its class
    (``TimeoutError``, ``openai.APITimeoutError``), or a full queue."""
    if isinstance(error, TimeoutError | queue.Full):
        return True
    return any("timeout" in cls.__name__.lower() for cls in type(error).__mro__)


def _says_nothing_of_the_text(error: BaseException) -> bool:
    """Whether a failure is the embedder's, not the text's: a timeout
    (`_is_timeout`), or whatever the embedding queue retries as transient
    (``_is_transient``: a rate limit, a connection or service failure, an
    overloaded or unavailable service, by the error's class name or its
    message)."""
    return _is_timeout(error) or _is_transient(error)


class _TurnBatch(NamedTuple):
    """What one request of the turn backfill came back with: ``{id, user_id,
    embedding}`` for each turn served, the rows of the turns the embedder refused
    when asked for alone, and whether the embedder stopped answering (the pass
    then ends)."""

    served: list[dict[str, Any]]
    refused: list[Any]
    late: bool


class _SilentRow:
    """How many texts asked for alone have failed in a way that says nothing of
    the text: in a row (`count`, which a probe answered or a text served or
    refused starts again) and since a text was last served (`total`, which only
    a text served starts again)."""

    def __init__(self) -> None:
        self.count = 0
        self.total = 0


def _served(row: Any, vector: list[float]) -> dict[str, Any]:
    return {"id": row["id"], "user_id": row.get("user_id"), "embedding": vector}


# What a text asked for alone came to: a vector, a refusal of the text, or a
# failure that says nothing of the text (other than a timeout, which raises).
_REFUSED = "refused"
_PASSED_OVER = "passed over"


def _embed_turn_alone(embedder: Any, row: Any) -> list[float] | str:
    """The vector of one turn's text, asked for alone; `_REFUSED` when the
    embedder refuses the text; `_PASSED_OVER` when it fails in a way that says
    nothing of the text (`_says_nothing_of_the_text`) other than a timeout.
    Raises `_NotAnswering` for a timeout."""
    try:
        vectors = embedder.embed([row["content"]], timeout=_TURN_EMBED_TIMEOUT_S)
    except Exception as e:
        if _is_timeout(e):
            raise _NotAnswering(repr(e)) from e
        if _says_nothing_of_the_text(e):
            logger.debug(f"Turn embedding backfill: turn {row['id']} is passed over this pass: {e}")
            return _PASSED_OVER
        logger.debug(f"Turn embedding backfill: turn {row['id']} could not be embedded: {e}")
        return _REFUSED
    if len(vectors) != 1:
        logger.debug(
            f"Turn embedding backfill: turn {row['id']} could not be embedded: "
            f"{len(vectors)} vectors came back for one text"
        )
        return _REFUSED
    return vectors[0]


def _not_answering(reason: str) -> None:
    logger.warning(
        f"Turn embedding backfill: the embedder is not answering ({reason}); the pass ends, nothing is "
        "marked, and the turns are asked for again on the next run"
    )


def _embed_turn_rows(embedder: Any, rows: list[Any], size: int | None, silent: _SilentRow) -> _TurnBatch:
    """Ask the embedder for `rows`: all of them in one request, or else one by
    one, setting aside each text it refuses alone.

    The request not answered in time ends the asking. The request failing in
    another way that says nothing of the texts is followed at once by a probe:
    not answered, the asking ends; answered, the texts are asked for one by one,
    as after a refusal. A text asked alone that fails in a way that says nothing
    of it, other than a timeout, is passed over for this pass (neither served
    nor set aside). After `_TURN_EMBED_SILENT_ROW` such failures in a row the
    embedder is probed: unanswered, the asking ends; answered, the row starts
    again. `_TURN_EMBED_PASSED_OVER_CAP` such failures with no text served between
    them (`silent`, kept across the pass) end the asking without a probe, and so
    does a timeout."""
    try:
        vectors = embedder.embed([row["content"] for row in rows], timeout=_TURN_EMBED_TIMEOUT_S)
        if len(vectors) == len(rows):
            silent.count = silent.total = 0
            return _TurnBatch([_served(row, vector) for row, vector in zip(rows, vectors, strict=True)], [], False)
        logger.debug(
            f"Turn embedding backfill: {len(vectors)} vectors came back for {len(rows)} turns; "
            "embedding them one by one"
        )
    except Exception as e:
        if _is_timeout(e):
            _not_answering(repr(e))
            return _TurnBatch([], [], True)
        if _says_nothing_of_the_text(e) and not _probe_answered(embedder, size):
            return _TurnBatch([], [], True)
        logger.debug(
            f"Turn embedding backfill: a request for {len(rows)} turns failed ({e}); embedding them one by one"
        )
    served: list[dict[str, Any]] = []
    refused: list[Any] = []
    for row in rows:
        try:
            outcome = _embed_turn_alone(embedder, row)
        except _NotAnswering as e:
            _not_answering(str(e))
            return _TurnBatch(served, refused, True)
        if outcome == _PASSED_OVER:
            silent.count += 1
            silent.total += 1
            if silent.total >= _TURN_EMBED_PASSED_OVER_CAP:
                _not_answering(f"{silent.total} texts failed saying nothing of the text, with none served between them")
                return _TurnBatch(served, refused, True)
            if silent.count >= _TURN_EMBED_SILENT_ROW:
                if not _probe_answered(embedder, size):
                    return _TurnBatch(served, refused, True)
                silent.count = 0
            continue
        silent.count = 0
        if outcome == _REFUSED:
            refused.append(row)
        else:
            silent.total = 0
            served.append(_served(row, cast(list[float], outcome)))
    return _TurnBatch(served, refused, False)


def _probe_answered(embedder: Any, size: int | None) -> bool:
    """Whether the embedder makes a vector of the store's size for a probe text
    (`_probe_text`, a request the model answers itself). When it makes none, it
    is not answering, which one WARNING says; a vector of another size is said in
    one ERROR."""
    try:
        probe = embedder.embed([_probe_text()], timeout=_TURN_EMBED_TIMEOUT_S)
    except Exception as e:
        _not_answering(f"a probe failed: {e!r}")
        return False
    if len(probe) != 1:
        _not_answering("a probe yielded no vector")
        return False
    return _sized_to_store([{"embedding": probe[0]}], size)


def _sized_to_store(items: list[dict[str, Any]], size: int | None) -> bool:
    """Whether every vector of `items` has the size the store takes (`size`;
    None takes any). When one has not, says so in one ERROR naming both sizes."""
    if size is None:
        return True
    for item in items:
        if len(item["embedding"]) != size:
            logger.error(
                f"Turn embedding backfill: the embedder made a vector of {len(item['embedding'])} values "
                f"and the store's turn vectors have {size}; nothing more is written, and the pass ends"
            )
            return False
    return True


def _backfill_turn_embeddings(limit: int = _TURN_EMBED_LIMIT) -> int:
    """Embed turns that were stored without a vector (bounded per run, newest first).

    A turn is stored whether or not the embedder could serve it
    (``AgentMemory.store_turns``), and vector search passes over it until it has a
    vector. This pass gives it one. The turns are embedded a few per request, and
    each request's vectors are written as soon as they are back. A request the
    embedder refuses is repeated text by text, and a text it refuses alone is set
    aside, so one text it cannot take does not hold back the others.

    **Only a refusal of the text counts.** A refusal of the text is any failure
    the embedding queue would not retry (``_is_transient`` false), a server
    error that is not marked as temporary included. A timeout (`_is_timeout`:
    any class named for one, and a full queue) ends the pass at once wherever it
    comes, and nothing is marked. A request for several texts that fails in
    another way that says nothing of the texts (what the queue retries as
    transient) is followed at once by a probe: not answered, the pass ends;
    answered, the texts are asked for one by one. A text asked alone that fails
    that way is passed over for this pass: not set aside, not asked again, not
    marked, and asked for again on the next run. After
    `_TURN_EMBED_SILENT_ROW` (3) of them in a row the embedder is probed:
    unanswered, the pass ends; answered, the row starts again and the pass goes
    on (a text served or refused starts it again too). `_TURN_EMBED_PASSED_OVER_CAP`
    (``_TURN_EMBED_CHUNK``) of them with no text served between them end the
    pass, with one WARNING and no further probe; a text served starts that count
    again.

    **A probe tells a refused text from an embedder that is not answering.** A
    probe is a short text with a token of its own (`_probe_text`), so the
    embedder's cache never answers it. A request that yields no vector at all
    (refused, and each of its texts refused alone) is followed at once by a
    probe: if that yields no vector, the pass ends and nothing is marked; if it
    yields one, the texts are set aside and the pass goes on.

    **A turn the embedder cannot take is given up on, with a probe on both
    sides.** At the end of the pass, if a text was set aside: a probe; each text
    set aside asked for once more, alone (a vector made now is written); then a
    probe again. The texts refused again are marked
    (``CrossUserStore.mark_turns_refused``) only if both probes were answered, so
    the store's `turns_missing_embeddings` passes them over while this embedder
    is in use. A pass that set texts aside logs one WARNING with the counts (set
    aside, served on the second ask, marked); a text refused alone is logged at
    DEBUG.

    **The pass ends early** when the embedder is not answering (one WARNING), and
    when it makes a vector of another size than the store takes
    (``turn_vector_size``), a probe's included: that vector is not written,
    nothing is marked, and one ERROR names both sizes.

    **Requests to an embedder that is not answering**, counted as requests of
    the pass: the embedding queue retries each (a transient failure, up to
    ``embedding_max_retries`` times, with backoff), and a provider's client may
    retry too. An embedder that is down costs one request and one probe a run
    (one request alone when it times out). One that fails every text in a way
    that says nothing of the text, while it answers probes, costs one request,
    six probes and sixteen texts (a probe after the request and after every third
    text, until the cap). One that refuses every request as though it refused
    the text costs one request, its texts one by one and one probe: at most
    ``_TURN_EMBED_CHUNK`` + 2.

    Returns the number of turns given a vector.
    """
    from ..memory.backend import cross_user_store

    store = cross_user_store()
    rows = store.turns_missing_embeddings(limit)
    if not rows:
        return 0
    embedder = get_embedder()
    size = store.turn_vector_size()
    embedded = 0
    set_aside: list[Any] = []
    silent = _SilentRow()
    for start in range(0, len(rows), _TURN_EMBED_CHUNK):
        batch = _embed_turn_rows(embedder, rows[start:start + _TURN_EMBED_CHUNK], size, silent)
        if not _sized_to_store(batch.served, size):
            return embedded
        if batch.served:
            store.set_turn_embeddings(batch.served)
            embedded += len(batch.served)
        if batch.late:
            return embedded
        if not batch.served and not _probe_answered(embedder, size):
            return embedded
        set_aside.extend(batch.refused)
    if set_aside:
        served, marked = _give_up_on_refused(store, embedder, set_aside, size)
        embedded += served
        logger.warning(
            f"Turn embedding backfill: {len(set_aside)} turn(s) set aside as refused, {served} served on the "
            f"second ask, {marked} marked as refused by this embedder"
        )
    return embedded


def _give_up_on_refused(store: Any, embedder: Any, rows: list[Any], size: int | None) -> tuple[int, int]:
    """The end of a turn backfill pass that set `rows` aside: a probe, each of
    `rows` asked for once more (what the embedder serves is written), then a
    probe again; the turns refused again are marked only if both probes were
    answered, and nothing is marked when a second ask fails in a way that says
    nothing of the text. Returns the number of turns given a vector and the number marked."""
    if not _probe_answered(embedder, size):
        return 0, 0
    served: list[dict[str, Any]] = []
    refused: list[Any] = []
    late = False
    for row in rows:
        try:
            outcome = _embed_turn_alone(embedder, row)
        except _NotAnswering as e:
            _not_answering(str(e))
            late = True
            break
        if outcome == _PASSED_OVER:
            _not_answering("a text asked for again failed saying nothing of the text")
            late = True
            break
        if outcome == _REFUSED:
            refused.append(row)
        else:
            served.append(_served(row, cast(list[float], outcome)))
    if not _sized_to_store(served, size):
        return 0, 0
    if served:
        store.set_turn_embeddings(served)
    if refused and not late and _probe_answered(embedder, size):
        store.mark_turns_refused([{"id": row["id"], "user_id": row.get("user_id")} for row in refused])
        return len(served), len(refused)
    return len(served), 0


def link_facts_to_entities() -> dict[str, Any]:
    """
    Backfill: link orphaned facts (no ``ABOUT`` edge) to existing entities.

    Deterministic, full-history repair for facts stored before/around the live
    linking fix. For each orphan fact it matches claim n-grams against a per-channel
    index of entity names/aliases/slugs (same semantics as
    ``find_entity_by_name_or_alias``) and creates ``(Fact)-[:ABOUT]->(:Entity)``
    edges. No LLM; it only links to entities that already exist (unlike the live
    path, it does not create stubs). Also backfills missing entity *embeddings*
    (bounded per run) so the write-time semantic band and ``--semantic`` dedupe
    can see pre-Slice-1 entities.

    It crosses users and learns nothing, so it runs with learning off too. A channel
    being extracted is left for a later run, and a fact that fails keeps no other one
    waiting.

    The job's cadence also carries the turn embedding backfill
    (``_backfill_turn_embeddings``): turns stored without a vector are given one,
    bounded per run. It is part of how a turn is stored, not of entity linking,
    so it runs whether or not ``entity_linking_enabled`` is on.

    Returns:
        Dict with items_processed, links_created, facts_still_orphan,
        embeddings_backfilled, turn_embeddings_backfilled, errors.
    """
    from ..memory.backend import cross_user_store

    turn_embeddings_backfilled = 0
    try:
        turn_embeddings_backfilled = _backfill_turn_embeddings()
        if turn_embeddings_backfilled:
            logger.info(f"🔗 Backfilled {turn_embeddings_backfilled} turn embedding(s)")
    except Exception as e:
        logger.warning(f"Turn embedding backfill failed (will retry next run): {e}")

    settings = get_settings()
    if not settings.entity_linking_enabled:
        logger.debug("Entity linking is disabled")
        return {"items_processed": 0, "links_created": 0,
                "facts_still_orphan": 0, "skipped": "disabled",
                "turn_embeddings_backfilled": turn_embeddings_backfilled}

    embeddings_backfilled = 0
    try:
        embeddings_backfilled = _backfill_entity_embeddings(
            settings.entity_embedding_backfill_batch)
        if embeddings_backfilled:
            logger.info(f"🔗 Backfilled {embeddings_backfilled} entity embedding(s)")
    except Exception as e:
        logger.warning(f"Entity embedding backfill failed (will retry next run): {e}")

    max_ngram = settings.entity_linking_max_ngram
    links_created = 0
    facts_processed = 0
    facts_still_orphan = 0
    errors: list[str] = []
    store = cross_user_store()

    # All orphan facts (no 7-day window) — bounded by a config cap.
    facts_to_link = _outside_extracts(store.orphan_facts(settings.entity_linking_max_facts), "fact")
    logger.info(f"Entity-link backfill: found {len(facts_to_link)} unlinked facts")

    # Cache one entity index per (user_id, channel) across the batch.
    index_cache: dict[tuple[str, str], dict[str, str]] = {}

    for record in facts_to_link:
        fact_id = record["fact_id"]
        claim = record["claim"] or ""
        user_id = record["user_id"]
        channel = record["channel"]
        facts_processed += 1

        try:
            cache_key = (user_id, channel)
            index = index_cache.get(cache_key)
            if index is None:
                index = _build_entity_index(user_id, channel)
                index_cache[cache_key] = index

            matched_ids: list[str] = []
            seen_ids: set = set()
            for phrase in _claim_entity_candidates(claim, max_ngram):
                eid = index.get(phrase) or index.get(phrase.lower()) or index.get(_slug(phrase))
                if eid and eid not in seen_ids:
                    seen_ids.add(eid)
                    matched_ids.append(eid)

            if not matched_ids:
                facts_still_orphan += 1
                continue

            store.link_fact_to_entities(fact_id, matched_ids, user_id=user_id)
            links_created += len(matched_ids)
            logger.debug(f"Backfill linked fact '{claim[:50]}...' to {len(matched_ids)} entities")

        except Exception as e:
            logger.warning(f"Failed to link fact {fact_id}: {e}")
            errors.append(f"{fact_id}:{e}")

    logger.info(
        f"Entity-link backfill complete: {facts_processed} processed, "
        f"{links_created} links created, {facts_still_orphan} still orphan"
    )

    return {
        "items_processed": facts_processed,
        "links_created": links_created,
        "facts_still_orphan": facts_still_orphan,
        "embeddings_backfilled": embeddings_backfilled,
        "turn_embeddings_backfilled": turn_embeddings_backfilled,
        "errors": errors,
    }
