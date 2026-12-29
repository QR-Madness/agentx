"""The consolidation sweep's queries.

The sweep (``consolidation/jobs.py``: ``consolidate_episodic_to_semantic`` and its
helpers) opens a store for each phase and threads it through its helpers, which
call these methods instead of running queries themselves. Every query here works on
the conversation being consolidated. Finding the conversations to consolidate spans
every user, so that lives in the cross-user store.

- **No session is held for a phase.** A phase of the sweep waits on a language
  model between its queries, for minutes at a time. Each call is its own short
  transaction, so nothing sits idle inside one and holds vacuum back.
- **Every call names the user** whose conversation is being consolidated, and runs
  in that user's row-level-security scope.
- **The similarity checks rank the user's own facts** (``nearest_rows``).
- **What went out of use counts against what was said before that.** The duplicate
  checks still find a fact that was replaced or forgotten: a claim from before then
  is not stored afresh. Said later, it is news. There is nothing in such a fact to
  contradict or correct, so it cannot veto another value either.
- **A turn has one mark**, ``consolidated_at`` (Alembic ``0013``). The marker a
  caller names says whose turns it is marking: ``consolidated`` marks user turns
  and ``self_consolidated`` assistant turns, so neither can mark the other's.
- **A turn is marked only while it holds the text that was read.** A turn stored
  again keeps its id, so a turn rewritten while the sweep was reading it would
  otherwise be marked with its new text unread.
- **Relationships are written the way semantic memory reads them:** one kind,
  ``RELATES_TO``, with the meaning in ``predicate`` and the confidence in its own
  column.
- **A limit keeps the newest.**
- **A needle of nothing finds nothing.**
- **What a model sent in place of a value costs that value, not the batch:** a
  relationship's meaning that is not text is stored as none, and a confidence
  that is not a number as unknown.

Names and claims are compared in lower case, folded by the database as in semantic
memory: in a database whose locale is ``C`` only the ASCII letters fold.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from sqlalchemy import text

from ..models import Entity
from ..query_utils import convert_all_datetimes
from .scope import user_scope
from .sql import COUNTS_FOR, SAID_AT, embedder_name, nearest_rows, require_user, similarity, texts, vector_literal

# The turn markers the sweep stamps: the only names `mark_turns` takes.
TURN_MARKERS = frozenset({"consolidated", "self_consolidated"})

# The sweep's reach: the channel being consolidated, and what every channel shares.
_REACH = "({f}channel = :channel OR {f}channel = '_global')"
# A fact a new claim can be weighed against: not superseded, and not forgotten.
_LIVE = "{f}superseded_at IS NULL AND {f}forgotten_at IS NULL"

# What a claim is a repetition of: a fact in use, and one that went out of use after the claim was
# said. What was replaced or forgotten before that can be said again, and then the newest word
# counts. Without a time for the claim, every fact on record counts.
_REPEATED = "COALESCE(GREATEST(superseded_at, forgotten_at) >= CAST(:said_at AS timestamptz), TRUE)"

# Whose turns each marker names (a test holds this to `TURN_MARKERS`).
_ROLE_OF_MARKER = {"consolidated": "user", "self_consolidated": "assistant"}

# The one in use first, then the one that went out of use last.
_THE_LAST_WORD = f"ORDER BY {_LIVE.format(f='')} DESC, GREATEST(superseded_at, forgotten_at) DESC, id LIMIT 1"

_FACT_WITH_HASH = text(f"""
    SELECT id, {_LIVE.format(f='')} AS in_use FROM memory_facts
     WHERE claim_hash = :claim_hash AND {_REACH.format(f='')} AND {_REPEATED}
     {_THE_LAST_WORD}
""")  # noqa: S608 — a constant

_LEGACY_FACT = text(rf"""
    SELECT id, {_LIVE.format(f='')} AS in_use FROM memory_facts
     WHERE claim_hash IS NULL
       AND lower(btrim(claim, E' \t\n\r')) = :normalized_claim
       AND {_REACH.format(f='')} AND {_REPEATED}
     {_THE_LAST_WORD}
""")  # noqa: S608 — a constant

# What an agent said is no later word than the user's.
_SAID_LATER = text(f"""
    SELECT {SAID_AT} > CAST(:said_at AS timestamptz)
      FROM memory_facts f
     WHERE f.id = :fact_id AND f.source IS DISTINCT FROM 'self_extraction'
""")  # noqa: S608 — a constant
# A fact that the user says again is as new as the message that says so, and so are its copies.
_SAID_AGAIN = text(f"""
    UPDATE memory_facts f
       SET source_turn_id = said.id
      FROM memory_facts known
      JOIN memory_turns said ON said.user_id = known.user_id AND said.id = :turn_id
     WHERE known.id = :fact_id AND f.user_id = known.user_id AND {_LIVE.format(f='f.')}
       AND (f.id = known.id OR (f.claim_hash = known.claim_hash AND (f.channel = :channel OR NOT starts_with(f.channel, '_project_'))))
       AND f.source IS DISTINCT FROM 'self_extraction' AND said.timestamp > {SAID_AT}
""")  # noqa: S608 — a constant

# A forgotten fact that is known again in the same words, from what was said since. What it had
# replaced counts as replaced by the new one.
_DROP_WHAT_IS_KNOWN_AGAIN = text(f"""
    WITH again AS (
        SELECT gone.user_id, gone.id AS gone_id, min(fresh.id) AS fresh_id
          FROM memory_facts gone
          JOIN memory_facts fresh ON fresh.user_id = gone.user_id AND fresh.claim_hash = gone.claim_hash
                                 AND fresh.channel = gone.channel AND fresh.created_at > gone.forgotten_at
         WHERE gone.forgotten_at IS NOT NULL AND {_LIVE.format(f='fresh.')}
         GROUP BY gone.user_id, gone.id
    ), handed_on AS (
        UPDATE memory_facts old SET superseded_by_id = again.fresh_id
          FROM again
         WHERE old.user_id = again.user_id AND old.superseded_by_id = again.gone_id
           AND old.id NOT IN (SELECT gone_id FROM again)
    )
    DELETE FROM memory_facts gone USING again
     WHERE gone.user_id = again.user_id AND gone.id = again.gone_id
""")  # noqa: S608 — a constant

# Driven from the entities named, through the facts about them: a user has far
# fewer entities than facts.
_FACTS_ABOUT_ENTITIES = text(f"""
    SELECT f.id, f.claim, f.confidence, f.temporal_context
      FROM memory_entities e
      JOIN memory_edges x ON x.user_id = e.user_id AND x.dst_type = 'entity' AND x.dst_id = e.id
                         AND x.rel = 'ABOUT' AND x.src_type = 'fact'
      JOIN memory_facts f ON f.user_id = x.user_id AND f.id = x.src_id
     WHERE lower(e.name) = ANY(CAST(:entity_names AS text[]))
       AND {_LIVE.format(f='f.')}
       AND {_REACH.format(f='f.')}
     GROUP BY f.user_id, f.id
     ORDER BY f.created_at DESC, f.id
     LIMIT :limit
""")  # noqa: S608 — constants; values are bound

_RECENT_FACTS = text(f"""
    SELECT id, claim, confidence, created_at
      FROM memory_facts
     WHERE {_LIVE.format(f='')} AND {_REACH.format(f='')}
     ORDER BY created_at DESC, id
     LIMIT :limit
""")  # noqa: S608 — constants; values are bound

_FACTS_CONTAINING = text(f"""
    SELECT id, claim
      FROM memory_facts
     WHERE {_LIVE.format(f='')} AND {_REACH.format(f='')}
       AND strpos(lower(claim), :needle) > 0
     ORDER BY created_at DESC, id
     LIMIT 5
""")  # noqa: S608 — constants; values are bound

# A new entity is stored whole. A known one keeps what it had (its aliases, its
# vector, its channel, when it was first seen) and takes the new name, type and
# salience; a description is replaced only by another description.
_STORE_ENTITIES = text("""
    INSERT INTO memory_entities
        (user_id, id, name, type, aliases, description, salience, channel, access_count,
         embedding, embedder)
    SELECT :user_id, e.id, e.name, e.type, COALESCE(e.aliases, '{}'), e.description, e.salience,
           :channel, 1, CAST(e.embedding AS vector),
           CASE WHEN e.embedding IS NULL THEN NULL ELSE CAST(:embedder AS text) END
      FROM jsonb_to_recordset(CAST(:entities AS jsonb))
           AS e(id text, name text, type text, aliases text[], description text,
                salience double precision, embedding text)
    ON CONFLICT (user_id, id) DO UPDATE
       SET name = EXCLUDED.name,
           type = EXCLUDED.type,
           description = COALESCE(EXCLUDED.description, memory_entities.description),
           salience = EXCLUDED.salience,
           last_accessed = NOW(),
           access_count = memory_entities.access_count + 1
""")

# The conversation mentions each entity, if the user has such a conversation.
_MENTION = text("""
    INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel)
    SELECT c.user_id, 'conversation', c.id, 'MENTIONS', 'entity', e.id, e.channel
      FROM memory_conversations c
      JOIN memory_entities e ON e.user_id = c.user_id AND e.id = ANY(CAST(:entity_ids AS text[]))
     WHERE c.id = :conv_id
    ON CONFLICT DO NOTHING
""")

# Both ends must be the user's own entities. Said again, a relationship keeps the
# higher of the two confidences.
_STORE_RELATIONSHIPS = text("""
    INSERT INTO memory_edges
        (user_id, src_type, src_id, rel, predicate, dst_type, dst_id, channel, confidence)
    SELECT s.user_id, 'entity', s.id, 'RELATES_TO', r.predicate, 'entity', t.id, s.channel,
           r.confidence
      FROM jsonb_to_recordset(CAST(:rels AS jsonb))
           AS r(source_id text, target_id text, predicate text, confidence double precision)
      JOIN memory_entities s ON s.id = r.source_id
      JOIN memory_entities t ON t.user_id = s.user_id AND t.id = r.target_id
    ON CONFLICT (user_id, src_type, src_id, rel, predicate, dst_type, dst_id) DO UPDATE
       SET confidence = GREATEST(memory_edges.confidence, EXCLUDED.confidence)
""")

_ENTITY_EXISTS = text("SELECT 1 FROM memory_entities WHERE id = :entity_id")

_LINK_FACTS = text("""
    INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel)
    SELECT f.user_id, 'fact', f.id, 'DERIVED_FROM', 'conversation', c.id, f.channel
      FROM memory_facts f
      JOIN memory_conversations c ON c.user_id = f.user_id AND c.id = :conv_id
     WHERE f.id = ANY(CAST(:fact_ids AS text[]))
    ON CONFLICT DO NOTHING
""")

# A turn of the right kind, and still the text that was read where the caller
# said what that was. The digest is taken of the text as UTF-8 on both sides,
# whatever the database's own encoding.
_MARK_TURNS = text("""
    UPDATE memory_turns AS t
       SET consolidated_at = NOW()
      FROM jsonb_to_recordset(CAST(:turns AS jsonb)) AS seen(id text, digest text)
     WHERE t.id = seen.id AND t.role = :role
       AND (seen.digest IS NULL
            OR encode(sha256(convert_to(t.content, 'UTF8')), 'hex') = seen.digest)
""")


# A conversation has turns of both kinds, so it keeps a coarse mark for each.
_MARK_USER_SWEEP = text("UPDATE memory_conversations SET consolidated = NOW() WHERE id = :conv_id")
_MARK_ASSISTANT_SWEEP = text(
    "UPDATE memory_conversations SET self_consolidated = NOW() WHERE id = :conv_id"
)


def _number(value: Any) -> float | None:
    """`value` if it is a number, else nothing. A confidence comes out of a model's
    JSON, where "high" or `true` may stand where a number was asked for."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class ConsolidationStore:
    """The sweep's queries. See the module docstring."""

    def __init__(self) -> None:
        # Nothing to hold: each call opens the scope of the user it names.
        self._session = None

    @classmethod
    @contextmanager
    def open(cls) -> Iterator[ConsolidationStore]:
        """A store for one phase of the sweep. It holds no session, so the phase
        can wait on a model for as long as it needs."""
        yield cls()

    # -- fact checks: one user's facts in a channel plus _global -----------------

    def fact_with_hash(
        self, user_id: str, channel: str, claim_hash: str, said_at: datetime | None = None,
    ) -> dict[str, Any] | None:
        """The user's fact with this claim hash in reach of `channel` that a claim said at
        `said_at` repeats: the one in use, or else the last one that was replaced or
        forgotten since. Without a time, whatever became of it. ``id`` and ``in_use``."""
        with user_scope(require_user(user_id)) as session:
            found = session.execute(
                _FACT_WITH_HASH, {"claim_hash": claim_hash, "channel": channel, "said_at": said_at},
            ).mappings().first()
        return dict(found) if found else None

    def legacy_fact_with_claim(
        self, user_id: str, channel: str, normalized_claim: str, said_at: datetime | None = None,
    ) -> dict[str, Any] | None:
        """`fact_with_hash` for a fact stored without a claim hash: it has this claim, compared
        lowercased and trimmed (`normalized_claim` arrives normalized). Every fact is stored
        with its hash, so only an imported fact can lack one."""
        with user_scope(require_user(user_id)) as session:
            found = session.execute(_LEGACY_FACT, {
                "normalized_claim": normalized_claim, "channel": channel, "said_at": said_at,
            }).mappings().first()
        return dict(found) if found else None

    def said_again(self, fact_id: str, turn_id: str | None, user_id: str, channel: str) -> None:
        """The user has said a known fact again, in this turn and in `channel`: a later turn
        becomes its source, and that of its copies in the memory that the channel shares."""
        with user_scope(require_user(user_id)) as session:
            session.execute(_SAID_AGAIN, {"fact_id": fact_id, "turn_id": turn_id, "channel": channel})

    def said_later(self, fact_id: str, user_id: str, said_at: datetime | None) -> bool:
        """Whether the user's fact was said after `said_at`. No without a time or a fact, and
        of what only an agent has said."""
        with user_scope(require_user(user_id)) as session:
            return bool(session.execute(_SAID_LATER, {"fact_id": fact_id, "said_at": said_at}).scalar())

    def facts_about_entities(
        self, entity_names: list[str], user_id: str, channel: str, limit: int,
    ) -> list[dict[str, Any]]:
        """The user's live facts in reach about any of the user's entities with one
        of these names (lowercase), newest first: ``id``, ``claim``, ``confidence``,
        ``temporal_context`` and a ``similarity_score`` of 1.0."""
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(_FACTS_ABOUT_ENTITIES, {
                "entity_names": texts(entity_names), "channel": channel, "limit": max(0, int(limit)),
            }).mappings().all()
        return [{**row, "similarity_score": 1.0} for row in rows]

    def similar_facts(
        self, embedding: list[float], user_id: str, channel: str, threshold: float, limit: int,
    ) -> list[dict[str, Any]]:
        """Those of the user's `limit` nearest live facts in reach that score above
        `threshold` against `embedding`, nearest first: ``id``, ``claim``,
        ``confidence``, ``temporal_context``, ``similarity_score``."""
        with user_scope(require_user(user_id)) as session:
            nearest = nearest_rows(
                session,
                table="memory_facts",
                columns="id, claim, confidence, temporal_context",
                where=f" AND {_LIVE.format(f='')} AND {_REACH.format(f='')}",
                params={"channel": channel},
                embedding=embedding,
                limit=limit,
            )
        scored = [{"similarity_score": similarity(row.pop("distance")), **row} for row in nearest]
        return [row for row in scored if row["similarity_score"] > threshold]

    def forgotten_facts(
        self, embedding: list[float], user_id: str, channel: str, likeness: float,
        said_at: datetime | None = None, seen: list[str] | None = None, limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Those of the user's `limit` nearest forgotten facts, of all that count for what is learned in
        `channel`, that are at least so like `embedding` (a plain cosine), nearest first: ``id`` and
        ``claim``. With `said_at` only what was forgotten since. Those in `seen` are left out."""
        with user_scope(require_user(user_id)) as session:
            nearest = nearest_rows(
                session,
                table="memory_facts",
                columns="id, claim",
                where=f" AND forgotten_at IS NOT NULL AND {COUNTS_FOR.format(f='')}"
                      " AND (CAST(:said_at AS timestamptz) IS NULL OR forgotten_at >= :said_at)"
                      " AND id <> ALL(CAST(:seen AS text[]))",
                params={"channel": channel, "said_at": said_at, "seen": texts(seen)},
                embedding=embedding,
                limit=limit,
            )
        return [row for row in nearest if 1.0 - row.pop("distance") >= likeness]

    def recent_facts(self, user_id: str, channel: str, limit: int) -> list[dict[str, Any]]:
        """The user's newest live facts in reach: ``id``, ``claim``, ``confidence``,
        ``created_at`` (an ISO string)."""
        with user_scope(require_user(user_id)) as session:
            rows = session.execute(
                _RECENT_FACTS, {"channel": channel, "limit": max(0, int(limit))},
            ).mappings().all()
        return [convert_all_datetimes(dict(row)) for row in rows]

    def facts_containing(self, user_id: str, channel: str, needle: str) -> list[dict[str, Any]]:
        """Up to five of the user's live facts in reach whose claim contains `needle`
        (lowercase), newest first: ``id``, ``claim``. Finds the fact a user
        correction targets; a needle of nothing finds nothing."""
        user = require_user(user_id)
        if not isinstance(needle, str) or not needle:
            return []
        with user_scope(user) as session:
            rows = session.execute(
                _FACTS_CONTAINING, {"channel": channel, "needle": needle},
            ).mappings().all()
        return [dict(row) for row in rows]

    # -- writes --------------------------------------------------------------------

    def store_entities(
        self, entities: list[Entity], conv_id: str, user_id: str, channel: str,
    ) -> None:
        """Upsert entities for the user in `channel`, each mentioned by the
        conversation when the user has it. A known entity keeps its first-seen
        fields, takes the new name, type and salience, and counts one more access.
        An id given twice is stored once, as it was last given."""
        user = require_user(user_id)
        rows = {
            entity.id: {
                "id": entity.id,
                "name": entity.name,
                "type": entity.type,
                "aliases": list(entity.aliases or []),
                "description": entity.description,
                "salience": entity.salience,
                "embedding": vector_literal(entity.embedding),
            }
            for entity in entities
        }
        if not rows:
            return
        with user_scope(user) as session:
            session.execute(_STORE_ENTITIES, {
                "user_id": user,
                "channel": channel,
                "embedder": embedder_name(),
                "entities": json.dumps(list(rows.values())),
            })
            session.execute(_MENTION, {"conv_id": conv_id, "entity_ids": list(rows)})

    def store_relationships(self, rels: list[dict[str, Any]], user_id: str | None = None) -> None:
        """Upsert relationships between the user's entities, from ``{source_id,
        target_id, rel_type, confidence}`` rows; a row naming an entity the user
        does not have is left out. A repeated relationship keeps the higher
        confidence. A meaning that is not text is stored as none, and a confidence
        that is not a number as unknown."""
        user = require_user(user_id)
        strongest: dict[tuple[str, str, str], float | None] = {}
        for rel in rels:
            source, target, meaning = rel.get("source_id"), rel.get("target_id"), rel.get("rel_type")
            if not isinstance(source, str) or not isinstance(target, str):
                continue
            key = (source, meaning if isinstance(meaning, str) else "", target)
            given = _number(rel.get("confidence"))
            held = strongest.get(key)
            if key not in strongest or held is None or (given is not None and given > held):
                strongest[key] = given
        if not strongest:
            return
        payload = [
            {"source_id": source, "predicate": predicate, "target_id": target, "confidence": confidence}
            for (source, predicate, target), confidence in strongest.items()
        ]
        with user_scope(user) as session:
            session.execute(_STORE_RELATIONSHIPS, {"rels": json.dumps(payload)})

    def entity_exists(self, entity_id: str, user_id: str | None = None) -> bool:
        """Whether the user has an entity with this id."""
        user = require_user(user_id)
        if not isinstance(entity_id, str):
            return False
        with user_scope(user) as session:
            return session.execute(_ENTITY_EXISTS, {"entity_id": entity_id}).first() is not None

    def link_facts_to_conversation(
        self, conv_id: str, fact_ids: list[str], user_id: str | None = None,
    ) -> None:
        """Record that each of the user's facts was derived from the user's
        conversation. Nothing is recorded for a fact or a conversation the user
        does not have."""
        user = require_user(user_id)
        ids = texts(fact_ids)
        if not ids:
            return
        with user_scope(user) as session:
            session.execute(_LINK_FACTS, {"conv_id": conv_id, "fact_ids": ids})

    def drop_what_is_known_again(self, user_id: str) -> None:
        """Take the user's forgotten facts off the record that are in use again in the same
        words and channel, because the user has said them since."""
        with user_scope(require_user(user_id)) as session:
            session.execute(_DROP_WHAT_IS_KNOWN_AGAIN)

    def mark_turns(
        self, turn_ids: list[str], prop: str, user_id: str | None = None,
        read: dict[str, str] | None = None,
    ) -> None:
        """Stamp the time of consolidation on the user's turns. ``prop`` (one of
        `TURN_MARKERS`) says whose turns: ``consolidated`` marks user turns,
        ``self_consolidated`` assistant turns; a turn of the other kind is left as
        it was. `read` is the text the sweep read of each turn, by turn id: a turn
        whose text has changed since is left unmarked, to be read again. A turn
        `read` does not mention is marked by its id alone."""
        if prop not in TURN_MARKERS:
            raise ValueError(f"unknown turn marker: {prop!r}")
        user = require_user(user_id)
        seen = [
            {"id": turn_id, "digest": _digest(content) if isinstance(content, str) else None}
            for turn_id in dict.fromkeys(texts(turn_ids))
            for content in ((read or {}).get(turn_id),)
        ]
        if not seen:
            return
        with user_scope(user) as session:
            session.execute(_MARK_TURNS, {"turns": json.dumps(seen), "role": _ROLE_OF_MARKER[prop]})

    def mark_conversation_consolidated(self, conv_id: str, user_id: str | None = None) -> None:
        """Stamp the conversation's coarse last-consolidated time (user turns)."""
        with user_scope(require_user(user_id)) as session:
            session.execute(_MARK_USER_SWEEP, {"conv_id": conv_id})

    def mark_conversation_self_consolidated(self, conv_id: str, user_id: str | None = None) -> None:
        """Stamp the conversation's coarse last-self-consolidated time (assistant turns)."""
        with user_scope(require_user(user_id)) as session:
            session.execute(_MARK_ASSISTANT_SWEEP, {"conv_id": conv_id})
