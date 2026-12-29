"""Cross-user memory operations: the one memory class whose methods span every user.

Every other memory class works within a user (and usually a channel). Admin, eval
and maintenance work needs the whole store: cluster snapshots and wipes, agent
renames that reach every user's copy of an agent, and the scheduled consolidation
maintenance (decay, archiving, promotion to ``_global``, pattern detection, the
entity backfills, the vectors of turns stored without one). That work goes through
here and nowhere else.

- **Two scopes, each for one thing.** Finding work spans every user, and
  maintenance that is the same for everyone does too: those run in the system
  scope, and this module is the only one that may name it. Acting on one user's
  row runs in that user's own scope, where row-level security holds the line.
- **An id belongs to its user.** Every row a cross-user read returns names its
  owner (``user_id``), and every write to one row takes that owner.
- **Every row has an owner.** A promoted ``_global`` copy belongs to the user it
  was promoted for, and is looked for among that user's rows. A detected strategy
  belongs to the owner of the conversation it was detected in, in that
  conversation's channel.
- **A promoted copy is the row it came from:** it keeps the vector, and a fact
  keeps the turn it was drawn from, so a lead back to the conversation can still
  be drawn.
- **A forgotten fact stays forgotten.** Decay, promotion and the link backfill
  pass it by.
- **Channels are a user's own.** The list, the existence check and the delete
  take the user and see only that user's rows.
- **Discovery picks its conversations first** and reads only their turns, in
  order.
- **A detected pattern's tools are in a fixed order,** so the same set of tools
  is the same strategy next time.
- **A source channel is recorded once** on a promoted row, however often the
  promotion runs.
- **Decay is done in passes.** One statement over every stale row writes each new
  row version to another page, and a row that leaves its page is entered into
  every index again, the vector index included: 7 seconds for 5,000 entities.
  Eight passes, each its own transaction over an eighth of the rows, leave every
  new version on its own page: under a tenth of a second, and nothing for the
  vector index to clean up.

The two doors, ``entity_maintenance()`` and ``eval_harness()``, open onto
``EntityMaintenance`` and ``EvalHarness``. Neither of those modules names the
system scope: maintenance is handed the one session it works in, and the harness
the way across users for the few things that span them.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import datetime, timedelta
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NamedTuple
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.orm import Session

from ..connections import get_postgres_session
from ..models import compute_claim_hash
from .scope import MEMORY_TABLES, system_scope, user_scope
from .semantic import ALIKE
from .sql import embedder_name, require_user, texts, vector_literal

if TYPE_CHECKING:
    from .entity_maintenance import EntityMaintenance
    from .eval_harness import EvalHarness

logger = logging.getLogger(__name__)

# The tables whose rows stand for something; edges join them.
_NODE_TABLES = tuple(table for table in MEMORY_TABLES if table != "memory_edges")
# The tables a user's memory can begin in.
_OWNED = (
    "memory_conversations", "memory_entities", "memory_facts", "memory_goals",
    "memory_strategies", "memory_procedures",
)
# The tables a channel's rows live in, and the name each goes by in a count.
_CHANNEL_FAMILIES = (
    ("turns", "memory_turns"), ("entities", "memory_entities"), ("facts", "memory_facts"),
    ("strategies", "memory_strategies"), ("goals", "memory_goals"),
    ("procedures", "memory_procedures"), ("conversations", "memory_conversations"),
)
# What the channel list counts.
_LISTED = ("turns", "entities", "facts", "strategies", "goals")

_COUNT_CONVERSATIONS = text("SELECT count(*) FROM memory_conversations")
_LIST_USERS = text(
    " UNION ".join(f"SELECT user_id FROM {table}" for table in _OWNED) + " ORDER BY user_id"  # noqa: S608 — constants
)

_RENAME_AGENT = text("""
    UPDATE memory_entities
       SET aliases = CASE
               WHEN CAST(:old_name AS text) IS NULL
                    OR lower(CAST(:old_name AS text)) = lower(:new_name)
                    OR EXISTS (SELECT 1 FROM unnest(aliases) AS held(alias)
                                WHERE lower(held.alias) = lower(CAST(:old_name AS text)))
               THEN aliases
               ELSE aliases || CAST(:old_name AS text)
           END,
           name = :new_name
     WHERE type = 'Agent' AND right(id, length(:suffix)) = :suffix
""")

_STORE_SIZE = text("""
    SELECT COALESCE(sum(pg_total_relation_size(c.oid)), 0)
      FROM pg_class c
      JOIN pg_namespace n ON n.oid = c.relnamespace
     WHERE c.relkind = 'r' AND n.nspname = current_schema()
       AND c.relname = ANY(CAST(:tables AS text[]))
""")

# Built from the constants above, never from input. A fact counts while it is in use;
# a channel is listed for whatever is on record in it.
_COUNTED = {"facts": "superseded_at IS NULL AND forgotten_at IS NULL"}
_FAMILY_COUNTS = ", ".join(
    f"count(*) FILTER (WHERE family = '{family}' AND counted) AS {family}" for family in _LISTED
)
_FAMILY_ROWS = " UNION ALL ".join(
    f"SELECT '{family}' AS family, channel, {_COUNTED.get(family, 'TRUE')} AS counted FROM {table}"  # noqa: S608
    for family, table in _CHANNEL_FAMILIES
)
# In code-point order, whatever the database's collation.
_CHANNELS = text(
    f"SELECT channel, {_FAMILY_COUNTS} FROM ({_FAMILY_ROWS}) AS held "  # noqa: S608
    'GROUP BY channel ORDER BY channel COLLATE "C"'
)
_IN_ANY_FAMILY = " OR ".join(
    f"EXISTS (SELECT 1 FROM {table} WHERE channel = :channel)"  # noqa: S608
    for _family, table in _CHANNEL_FAMILIES
)
_CHANNEL_EXISTS = text(f"SELECT {_IN_ANY_FAMILY}")  # noqa: S608

# How many passes a decay takes: a power of two, each row falling in one pass by a
# hash of its key. A pass has to be small enough that the new versions of its rows
# fit in the room their pages keep free (a fifth, Alembic `0011`); the pass after
# it then reuses the room the old versions gave up. Measured on 5,000 entities and
# 10,000 facts with vectors: one statement took 7.3 s and 18 s; eight passes took
# 0.09 to 0.13 s and 0.12 to 0.24 s, with every update staying on its page.
_DECAY_PASSES = 8
_IN_PASS = f"(hashtext(user_id || ':' || id) & {_DECAY_PASSES - 1}) = :pass_number"

_NOW = text("SELECT NOW()")
_DECAY_ENTITIES = text(f"""
    WITH decayed AS (
        UPDATE memory_entities SET salience = salience * :rate
         WHERE last_accessed < :before AND {_IN_PASS}
        RETURNING 1
    ) SELECT count(*) FROM decayed
""")  # noqa: S608 — a constant
_DECAY_FACTS = text(f"""
    WITH decayed AS (
        UPDATE memory_facts SET confidence = confidence * :rate
         WHERE created_at < :before AND source = 'inferred'
           AND forgotten_at IS NULL AND {_IN_PASS}
        RETURNING 1
    ) SELECT count(*) FROM decayed
""")  # noqa: S608 — a constant

_ARCHIVE = text("""
    WITH old AS (
        UPDATE memory_conversations SET archived = TRUE
         WHERE started_at < NOW() - make_interval(days => :days) AND NOT archived
        RETURNING user_id, id
    ), turns AS (
        UPDATE memory_turns t SET archived = TRUE
          FROM old
         WHERE t.user_id = old.user_id AND t.conversation_id = old.id
        RETURNING 1
    )
    SELECT count(*) FROM old
""")
_PRUNE = text("""
    WITH gone AS (
        DELETE FROM memory_entities e
         WHERE e.salience < 0.1 AND e.last_accessed < NOW() - INTERVAL '30 days'
           AND NOT EXISTS (
               SELECT 1 FROM memory_edges x
                WHERE x.user_id = e.user_id AND x.dst_type = 'entity' AND x.dst_id = e.id
                  AND x.rel = 'ABOUT' AND x.src_type = 'fact')
        RETURNING 1
    ) SELECT count(*) FROM gone
""")

_RESET_CONVERSATIONS = text("""
    WITH reset AS (
        UPDATE memory_conversations SET consolidated = NULL, self_consolidated = NULL
         WHERE consolidated IS NOT NULL OR self_consolidated IS NOT NULL
        RETURNING 1
    ) SELECT count(*) FROM reset
""")
_RESET_TURNS = text("UPDATE memory_turns SET consolidated_at = NULL WHERE consolidated_at IS NOT NULL")

_PROMOTABLE_ENTITIES = text("""
    SELECT e.user_id, e.id, e.name, e.type, e.salience, e.access_count,
           -- It may say in short what the user has had forgotten about the same person or thing.
           CASE WHEN EXISTS (
               SELECT 1 FROM memory_facts gone
                WHERE gone.user_id = e.user_id AND gone.forgotten_at IS NOT NULL
                  AND position(lower(e.name) IN lower(gone.claim)) > 0) THEN NULL ELSE e.description END AS description,
           e.channel AS source_channel, mentions.conv_count
      FROM memory_entities e
      JOIN LATERAL (
          SELECT count(DISTINCT x.src_id) AS conv_count
            FROM memory_edges x
           WHERE x.user_id = e.user_id AND x.dst_type = 'entity' AND x.dst_id = e.id
             AND x.rel = 'MENTIONS' AND x.src_type = 'conversation'
      ) AS mentions ON TRUE
     WHERE e.channel <> '_global'
       AND e.salience >= :min_confidence
       AND e.access_count >= :min_access
       AND mentions.conv_count >= :min_conversations
     ORDER BY e.user_id, e.id
""")
_GLOBAL_ENTITY_NAMED = text("""
    SELECT id, salience FROM memory_entities
     WHERE channel = '_global' AND name = :name
     ORDER BY salience DESC, id
     LIMIT 1
""")
_RAISE_ENTITY = text("""
    UPDATE memory_entities
       SET salience = :raised, last_promoted = NOW(),
           promoted_from = CASE WHEN CAST(:source AS text) = ANY(promoted_from) THEN promoted_from
                                ELSE promoted_from || CAST(:source AS text) END
     WHERE id = :id AND channel = '_global'
""")
# The copy takes what the caller names and, where there is a source row, the rest of it.
_CREATE_GLOBAL_ENTITY = text("""
    INSERT INTO memory_entities
        (user_id, id, name, type, aliases, description, salience, channel, access_count,
         promoted_from, promoted_at, embedding, embedder)
    SELECT :user_id, :id, :name, COALESCE(CAST(:type AS text), src.type, 'Concept'),
           COALESCE(src.aliases, '{}'), CAST(:description AS text),
           :salience, '_global', 0, ARRAY[CAST(:source AS text)], NOW(), src.embedding, src.embedder
      FROM (SELECT 1) AS one
      LEFT JOIN memory_entities src ON src.id = CAST(:source_id AS text)
""")

_PROMOTABLE_FACTS = text("""
    SELECT f.user_id, f.id, f.claim, f.confidence, f.access_count, f.source, f.channel AS source_channel,
           COALESCE(t.timestamp, f.created_at) AS said_at
      FROM memory_facts f
      LEFT JOIN memory_turns t ON t.user_id = f.user_id AND t.id = f.source_turn_id
     WHERE f.channel <> '_global'
       AND f.superseded_at IS NULL AND f.forgotten_at IS NULL
       AND f.confidence >= :min_confidence
       AND f.access_count >= :min_access
     ORDER BY f.user_id, f.id
""")
_GLOBAL_FACT_WITH_CLAIM = text("""
    SELECT id, confidence FROM memory_facts
     WHERE channel = '_global' AND claim = :claim AND superseded_at IS NULL AND forgotten_at IS NULL
     ORDER BY confidence DESC, id
     LIMIT 1
""")
# What was replaced outside projects, or forgotten anywhere, since then is not to be known in every chat
# again because a project still has it. What sounds like something forgotten counts too: nobody is asked
# here, and a fact that is not promoted is still known where it was said. An agent's own words bring back
# nothing that was forgotten, whenever they were said.
_SAME_WORDS = "(gone.claim_hash = f.claim_hash OR lower(btrim(gone.claim)) = lower(btrim(f.claim)))"
_OUT_OF_USE_SINCE = text(f"""
    SELECT 1 FROM memory_facts f
      JOIN memory_facts gone ON gone.user_id = f.user_id
     WHERE f.id = :fact_id AND (
           (gone.forgotten_at >= CASE WHEN f.source = 'self_extraction' THEN '-infinity' ELSE CAST(:said_at AS timestamptz) END
            AND ({_SAME_WORDS} OR (gone.embedder = f.embedder AND 1 - (gone.embedding <=> f.embedding) >= {ALIKE})))
        OR (gone.superseded_at >= CAST(:said_at AS timestamptz) AND NOT starts_with(gone.channel, '_project_') AND {_SAME_WORDS}))
     LIMIT 1
""")  # noqa: S608 — a constant; values are bound
# What a rebuild keeps on record: what the user has had forgotten, and what that had replaced. The next
# sweep reads every message again, and would learn both anew.
_KEPT_FACTS = """
    WITH RECURSIVE kept AS (
        SELECT user_id, id FROM memory_facts WHERE forgotten_at IS NOT NULL
        UNION
        SELECT old.user_id, old.id FROM memory_facts old
          JOIN kept ON kept.user_id = old.user_id AND old.superseded_by_id = kept.id
    ) SELECT user_id, id FROM kept
"""
_RAISE_FACT = text("""
    UPDATE memory_facts
       SET confidence = :raised, last_promoted = NOW(),
           promoted_from = CASE WHEN CAST(:source AS text) = ANY(promoted_from) THEN promoted_from
                                ELSE promoted_from || CAST(:source AS text) END
     WHERE id = :id AND channel = '_global'
""")
_CREATE_GLOBAL_FACT = text("""
    INSERT INTO memory_facts
        (user_id, id, claim, claim_hash, confidence, source, source_turn_id, channel,
         access_count, salience, temporal_context, promoted_from, promoted_at, embedding, embedder)
    SELECT :user_id, :id, :claim, :claim_hash, :confidence,
           COALESCE(CAST(:fact_source AS text), src.source, 'promotion'), src.source_turn_id,
           '_global', 0,
           -- What somebody marked in a project is a key fact there, not in every chat.
           CASE WHEN starts_with(src.channel, '_project_') THEN LEAST(src.salience, 0.5)
                ELSE COALESCE(src.salience, 0.5) END, src.temporal_context,
           ARRAY[CAST(:source_channel AS text)], NOW(), src.embedding, src.embedder
      FROM (SELECT 1) AS one
      LEFT JOIN memory_facts src ON src.id = CAST(:source_id AS text)
""")

_PATTERN_SOURCES = text("""
    SELECT c.user_id, c.id AS conversation_id, c.channel, c.outcome_task_type AS task_type, used.tools
      FROM memory_conversations c
      JOIN LATERAL (
          SELECT array_agg(DISTINCT i.tool_name ORDER BY i.tool_name) AS tools
            FROM memory_tool_invocations i
           WHERE i.user_id = c.user_id AND i.conversation_id = c.id
      ) AS used ON used.tools IS NOT NULL
     WHERE c.outcome_success AND NOT c.patterns_extracted
     ORDER BY c.started_at, c.user_id, c.id
     LIMIT 20
""")
# Held to the end of the transaction: a second run that read the same
# conversation waits here, then finds it counted.
_UNCOUNTED_CONVERSATION = text("""
    SELECT channel FROM memory_conversations
     WHERE id = :conversation_id AND NOT patterns_extracted
       FOR UPDATE
""")
# Nothing in the schema makes a strategy unique, so two conversations that show
# the same new pattern at once would each mint it. One at a time, per pattern.
_ONE_PATTERN_AT_A_TIME = text("SELECT pg_advisory_xact_lock(hashtextextended(:pattern, 0))")
_FIND_PATTERN = text("""
    SELECT id FROM memory_strategies
     WHERE channel = :channel AND context_pattern = :task_type
       AND tool_sequence = CAST(:tools AS text[])
     ORDER BY created_at, id
     LIMIT 1
       FOR UPDATE
""")
_COUNT_PATTERN = text("""
    UPDATE memory_strategies SET success_count = success_count + 1, last_used = NOW()
     WHERE id = :id
""")
_CREATE_PATTERN = text("""
    INSERT INTO memory_strategies
        (user_id, id, description, context_pattern, tool_sequence, success_count, failure_count,
         channel, embedding, embedder)
    VALUES
        (:user_id, :id, :description, :task_type, CAST(:tools AS text[]), 1, 0,
         :channel, CAST(:embedding AS vector), :embedder)
""")
_PATTERN_SUCCEEDED = text("""
    INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel)
    VALUES (:user_id, 'strategy', :id, 'SUCCEEDED_IN', 'conversation', :conversation_id, :channel)
    ON CONFLICT DO NOTHING
""")
_PATTERNS_EXTRACTED = text(
    "UPDATE memory_conversations SET patterns_extracted = TRUE WHERE id = :conversation_id"
)

_OWNERS = text("SELECT user_id FROM memory_conversations WHERE id = :conversation_id LIMIT 2")

_ENTITIES_WITHOUT_VECTOR = text("""
    SELECT user_id, id, name, description, type
      FROM memory_entities
     WHERE embedding IS NULL
     ORDER BY user_id, id
     LIMIT :limit
""")
_SET_ENTITY_VECTORS = text("""
    UPDATE memory_entities e
       SET embedding = CAST(given.embedding AS vector), embedder = :embedder
      FROM jsonb_to_recordset(CAST(:items AS jsonb)) AS given(user_id text, id text, embedding text)
     WHERE e.user_id = given.user_id AND e.id = given.id
""")

# Newest first: a turn stored a moment ago is the one a search is most likely to
# want, and it is reached however many older ones are still waiting. A turn with
# no text (nothing but whitespace) has nothing to embed and is left as it is.
#
# A row with no vector and an embedder named is a turn that embedder was asked
# for and could not take (`mark_turns_refused`): it is passed over while that
# embedder is the one in use, and asked for again under another.
_TURNS_WITHOUT_VECTOR = text("""
    SELECT user_id, id, content
      FROM memory_turns
     WHERE embedding IS NULL AND content ~ '\\S'
       AND embedder IS DISTINCT FROM :embedder
     ORDER BY timestamp DESC, user_id, id
     LIMIT :limit
""")
# The size the turns' vector column was built with (-1 for a column with no size).
_TURN_VECTOR_SIZE = text("""
    SELECT atttypmod FROM pg_attribute
     WHERE attrelid = 'memory_turns'::regclass AND attname = 'embedding'
""")
# A vector of another size than the column takes is not written (the statement
# would otherwise fail for every row it was given).
_SET_TURN_VECTORS = text("""
    UPDATE memory_turns t
       SET embedding = CAST(given.embedding AS vector), embedder = :embedder
      FROM jsonb_to_recordset(CAST(:items AS jsonb)) AS given(user_id text, id text, embedding text)
     WHERE t.user_id = given.user_id AND t.id = given.id AND t.embedding IS NULL
       AND (SELECT atttypmod FROM pg_attribute
             WHERE attrelid = 'memory_turns'::regclass AND attname = 'embedding')
           IN (-1, vector_dims(CAST(given.embedding AS vector)))
""")
_MARK_TURNS_REFUSED = text("""
    UPDATE memory_turns t
       SET embedder = :embedder
      FROM jsonb_to_recordset(CAST(:items AS jsonb)) AS given(user_id text, id text)
     WHERE t.user_id = given.user_id AND t.id = given.id AND t.embedding IS NULL
""")

# A live fact that is about no entity the user still has.
_ORPHAN_FACTS = text("""
    SELECT f.id AS fact_id, f.claim, f.user_id, f.channel
      FROM memory_facts f
     WHERE f.superseded_at IS NULL AND f.forgotten_at IS NULL
       AND NOT EXISTS (
           SELECT 1 FROM memory_edges x
             JOIN memory_entities e ON e.user_id = x.user_id AND e.id = x.dst_id
            WHERE x.user_id = f.user_id AND x.src_type = 'fact' AND x.src_id = f.id
              AND x.rel = 'ABOUT' AND x.dst_type = 'entity')
     ORDER BY f.user_id, f.channel, f.id
     LIMIT :cap
""")
_LINK_BACKFILL = text("""
    INSERT INTO memory_edges
        (user_id, src_type, src_id, rel, dst_type, dst_id, channel, confidence, props)
    SELECT f.user_id, 'fact', f.id, 'ABOUT', 'entity', e.id, f.channel, 0.85, CAST(:props AS jsonb)
      FROM memory_facts f
      JOIN memory_entities e ON e.user_id = f.user_id AND e.id = ANY(CAST(:entity_ids AS text[]))
     WHERE f.id = :fact_id
    ON CONFLICT DO NOTHING
""")

_CENSUS = text("""
    SELECT newest.user_id, newest.id, newest.consolidated,
           (SELECT count(*) FROM memory_turns t
             WHERE t.user_id = newest.user_id AND t.conversation_id = newest.id) AS turn_count
      FROM (SELECT user_id, id, consolidated, started_at FROM memory_conversations
             ORDER BY started_at DESC, user_id, id LIMIT 20) AS newest
     ORDER BY newest.started_at DESC, newest.user_id, newest.id
""")

# The ten most recently started conversations that still have a turn of `{role}` to
# read, and only those turns. The conversations are chosen before any turn is
# read, so a store with everything still to do costs no more than one with ten. The
# one with the newest message comes last: it has the last word.
_PENDING = """
    WITH due AS (
        SELECT c.user_id, c.id, c.channel, c.agent_id, c.started_at
          FROM memory_conversations c
         WHERE (CAST(:only AS text) IS NULL OR c.id = CAST(:only AS text)) {agent}
           AND EXISTS (SELECT 1 FROM memory_turns t
                        WHERE t.user_id = c.user_id AND t.conversation_id = c.id
                          AND t.role = '{role}' AND t.consolidated_at IS NULL)
         ORDER BY c.started_at DESC, c.user_id, c.id
         LIMIT 10
    )
    SELECT due.id AS conversation_id, due.user_id, due.channel, due.agent_id, unread.turns
      FROM due
     CROSS JOIN LATERAL (
        SELECT jsonb_agg({turn} ORDER BY t.turn_index) AS turns, max(t.timestamp) AS last_said
          FROM memory_turns t
         WHERE t.user_id = due.user_id AND t.conversation_id = due.id
           AND t.role = '{role}' AND t.consolidated_at IS NULL
     ) AS unread
     ORDER BY unread.last_said, due.user_id, due.id
"""
_PENDING_USER = text(_PENDING.format(
    role="user", agent="",
    turn="""jsonb_build_object('id', t.id, 'content', t.content, 'said_at', t.timestamp, 'responder_agent_id', (
                SELECT reply.agent_id FROM memory_turns reply
                 WHERE reply.user_id = t.user_id AND reply.conversation_id = t.conversation_id
                   AND reply.turn_index = t.turn_index + 1))""",
))
_PENDING_ASSISTANT = text(_PENDING.format(
    role="assistant", agent="AND c.agent_id IS NOT NULL",
    turn="jsonb_build_object('content', t.content, 'id', t.id, 'agent_id', t.agent_id)",
))

_GENERIC_AGENT_FACTS = text("""
    SELECT id, claim, user_id FROM memory_facts
     WHERE channel = :channel
       AND (lower(claim) LIKE 'agent%' OR lower(claim) LIKE 'the agent%')
     ORDER BY user_id, id
""")
_REWRITE_CLAIM = text(
    "UPDATE memory_facts SET claim = :claim, claim_hash = :claim_hash WHERE id = :fact_id"
)
_LINK_AGENT = text("""
    INSERT INTO memory_edges (user_id, src_type, src_id, rel, dst_type, dst_id, channel)
    SELECT f.user_id, 'fact', f.id, 'ABOUT', 'entity', e.id, f.channel
      FROM memory_facts f
      JOIN memory_entities e ON e.user_id = f.user_id AND e.id = :entity_id
     WHERE f.id = :fact_id
    ON CONFLICT DO NOTHING
""")


def _rows(session: Session, statement: Any, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return [dict(row) for row in session.execute(statement, params or {}).mappings()]


def _deleted(session: Session, table: str, where: str = "", params: dict[str, Any] | None = None) -> int:
    """Delete rows of `table` (the caller's constant, as is `where`) and say how many went."""
    statement = text(
        f"WITH gone AS (DELETE FROM {table} {where} RETURNING 1) SELECT count(*) FROM gone"  # noqa: S608
    )
    return int(session.execute(statement, params or {}).scalar_one())


class WipeResult(NamedTuple):
    """What `CrossUserStore.wipe_all` removed."""

    # Rows of the memory tables that stood for something, edges apart.
    memory_rows: int
    log_rows: int
    # Set when the transcript half failed; the memory half has already run.
    log_error: str | None


def wipe_logs() -> tuple[int, str | None]:
    """Empty the transcript and audit tables (`conversation_logs`, `memory_audit_log`).
    Returns the rows removed and, if it failed part-way, the error: the caller has
    already wiped the memory store itself and reports both."""
    log_rows = 0
    try:
        with get_postgres_session() as pg:
            for statement in ("DELETE FROM conversation_logs", "DELETE FROM memory_audit_log"):
                log_rows += pg.execute(text(statement)).rowcount  # pyright: ignore[reportAttributeAccessIssue]
    except Exception as e:  # noqa: BLE001 — reported to the caller, which decides what to say
        return log_rows, str(e)
    return log_rows, None


class CrossUserStore:
    """Operations across every user. Callers own any safety gating (see `wipe_all`)."""

    def count_conversations(self) -> int:
        """Conversations stored, across all users."""
        with system_scope() as session:
            return int(session.execute(_COUNT_CONVERSATIONS).scalar_one())

    def list_user_ids(self) -> list[str]:
        """Every user id that has memory in the store, in order."""
        with system_scope() as session:
            return [row.user_id for row in session.execute(_LIST_USERS)]

    def wipe_all(self) -> WipeResult:
        """DESTROY all memory: every row of every memory table, then the transcript
        and audit tables (`conversation_logs`, `memory_audit_log`). `memory_rows`
        counts the rows that stood for something, not the edges between them. A
        failure in the second half doesn't undo the first; it comes back as
        `log_error` with the rows removed so far."""
        removed = 0
        with system_scope() as session:
            for table in reversed(MEMORY_TABLES):  # what refers, before what it refers to
                gone = _deleted(session, table)
                if table in _NODE_TABLES:
                    removed += gone
        log_rows, log_error = wipe_logs()
        return WipeResult(removed, log_rows, log_error)

    def rename_agent_entities(self, agent_id: str, old_name: str | None, new_name: str) -> None:
        """Rename the agent's memory entity for every user, keeping the old name as
        an alias. `agent_id` is the stable key (entity ids end in ``:{agent_id}``);
        an old name already present as an alias, or equal to the new name ignoring
        case, isn't added again."""
        with system_scope() as session:
            session.execute(_RENAME_AGENT, {
                "old_name": old_name, "new_name": new_name, "suffix": f":{agent_id}",
            })

    def size_mb(self) -> float | None:
        """What the memory tables occupy, indexes included, in MB. None if the
        database will not say."""
        try:
            with get_postgres_session() as session:
                size = session.execute(_STORE_SIZE, {"tables": list(MEMORY_TABLES)}).scalar_one()
            return round(float(size) / 1024 / 1024, 2)
        except Exception:  # noqa: BLE001 — a figure for a dashboard; its absence is not an error
            return None

    # -- channels: a user's own -------------------------------------------------

    def list_channels(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Every channel the user's memory uses, with its turn, entity, fact,
        strategy and goal counts, ordered by name. Of the facts, those in use count."""
        with user_scope(require_user(user_id)) as session:
            return _rows(session, _CHANNELS)

    def channel_exists(self, channel: str, user_id: str | None = None) -> bool:
        """Whether anything of the user's is in `channel`."""
        with user_scope(require_user(user_id)) as session:
            return bool(session.execute(_CHANNEL_EXISTS, {"channel": channel}).scalar_one())

    def delete_channel(self, channel: str, user_id: str | None = None) -> dict[str, int]:
        """Delete every turn, entity, fact, strategy, goal, procedure and
        conversation of the user's in `channel`, with the tool calls recorded
        there. Returns how many of each went."""
        in_channel = {"channel": channel}
        with user_scope(require_user(user_id)) as session:
            deleted = {
                family: _deleted(session, table, "WHERE channel = :channel", in_channel)
                for family, table in _CHANNEL_FAMILIES
            }
            _deleted(session, "memory_tool_invocations", "WHERE channel = :channel", in_channel)
        return deleted

    # -- consolidation maintenance (the scheduled background jobs) -------------

    def decay_salience(self, entity_rate: float, fact_rate: float) -> tuple[int, int]:
        """Multiply the salience of entities untouched for a day by `entity_rate`,
        and the confidence of week-old inferred facts by `fact_rate`, a forgotten
        fact excepted. Returns ``(entities_decayed, facts_decayed)``.

        Each row decays once, in one of `_DECAY_PASSES` transactions (see there for
        why). What counts as untouched is settled before the first pass."""
        with system_scope() as session:
            now = session.execute(_NOW).scalar_one()
        entities = facts = 0
        for pass_number in range(_DECAY_PASSES):
            with system_scope() as session:
                entities += session.execute(_DECAY_ENTITIES, {
                    "rate": entity_rate, "before": now - timedelta(days=1), "pass_number": pass_number,
                }).scalar_one()
                facts += session.execute(_DECAY_FACTS, {
                    "rate": fact_rate, "before": now - timedelta(days=7), "pass_number": pass_number,
                }).scalar_one()
        return int(entities), int(facts)

    def archive_and_prune(self, retention_days: int) -> tuple[int, int]:
        """Archive conversations (and their turns) older than `retention_days`, then
        delete entities of very low salience, untouched for 30 days, that no fact is
        about. Returns ``(archived_conversations, deleted_entities)``."""
        with system_scope() as session:
            archived = session.execute(_ARCHIVE, {"days": int(retention_days)}).scalar_one()
            pruned = session.execute(_PRUNE).scalar_one()
        return int(archived), int(pruned)

    def reset_consolidation_markers(self) -> int:
        """Clear the consolidation marks on every conversation and turn, so the next
        sweep consolidates everything again. Returns how many conversations were reset."""
        with system_scope() as session:
            reset = session.execute(_RESET_CONVERSATIONS).scalar_one()
            session.execute(_RESET_TURNS)
        return int(reset)

    def delete_semantic_memories(self) -> tuple[int, int, int]:
        """DESTROY every fact, entity and strategy (turns and conversations stay), but for
        `_KEPT_FACTS`. Returns ``(facts, entities, strategies)`` deleted."""
        with system_scope() as session:
            facts = _deleted(session, "memory_facts", f"WHERE (user_id, id) NOT IN ({_KEPT_FACTS})")
            entities = _deleted(session, "memory_entities")
            strategies = _deleted(session, "memory_strategies")
        return facts, entities, strategies

    # -- promotion to _global: found across users, made for one ------------------

    def promotable_entities(
        self, min_confidence: float, min_access: int, min_conversations: int,
    ) -> list[Any]:
        """Entities outside ``_global`` that meet the promotion bar, each with its
        owner (``user_id``) and the number of conversations that mention it
        (``conv_count``)."""
        with system_scope() as session:
            return _rows(session, _PROMOTABLE_ENTITIES, {
                "min_confidence": min_confidence, "min_access": min_access,
                "min_conversations": min_conversations,
            })

    def global_entity_named(self, name: str, user_id: str | None = None) -> Any | None:
        """The user's ``_global`` entity called `name` (its ``id`` and ``salience``), if any."""
        with user_scope(require_user(user_id)) as session:
            row = session.execute(_GLOBAL_ENTITY_NAMED, {"name": name}).mappings().first()
        return dict(row) if row else None

    def raise_promoted_entity(
        self, entity_id: str, salience: float, source_channel: str, user_id: str | None = None,
    ) -> None:
        """Raise the salience of the user's ``_global`` entity and record where the
        promotion came from."""
        with user_scope(require_user(user_id)) as session:
            session.execute(_RAISE_ENTITY, {"id": entity_id, "raised": salience, "source": source_channel})

    def create_global_entity(
        self, entity_id: str, name: str, entity_type: str | None, description: str | None,
        salience: float, source_channel: str, user_id: str | None = None,
        source_id: str | None = None,
    ) -> None:
        """Create the user's ``_global`` copy of an entity promoted from
        `source_channel`. With `source_id`, the copy keeps that entity's aliases and
        vector."""
        user = require_user(user_id)
        with user_scope(user) as session:
            session.execute(_CREATE_GLOBAL_ENTITY, {
                "user_id": user, "id": entity_id, "name": name, "type": entity_type,
                "description": description, "salience": salience, "source": source_channel,
                "source_id": source_id,
            })

    def promotable_facts(self, min_confidence: float, min_access: int) -> list[Any]:
        """Live facts outside ``_global`` that meet the promotion bar, each with its
        owner (``user_id``) and when it was said (``said_at``)."""
        with system_scope() as session:
            return _rows(session, _PROMOTABLE_FACTS, {
                "min_confidence": min_confidence, "min_access": min_access,
            })

    def global_fact_with_claim(self, claim: str, user_id: str | None = None) -> Any | None:
        """The user's live ``_global`` fact with exactly this claim (its ``id`` and
        ``confidence``), if any."""
        with user_scope(require_user(user_id)) as session:
            row = session.execute(_GLOBAL_FACT_WITH_CLAIM, {"claim": claim}).mappings().first()
        return dict(row) if row else None

    def out_of_use_since(self, fact_id: str, said_at: datetime, user_id: str | None = None) -> bool:
        """Whether what this fact of the user's says was replaced outside projects, or forgotten anywhere,
        since `said_at`."""
        with user_scope(require_user(user_id)) as session:
            gone = session.execute(_OUT_OF_USE_SINCE, {"fact_id": fact_id, "said_at": said_at})
            return gone.first() is not None

    def raise_promoted_fact(
        self, fact_id: str, confidence: float, source_channel: str, user_id: str | None = None,
    ) -> None:
        """Raise the confidence of the user's ``_global`` fact and record where the
        promotion came from."""
        with user_scope(require_user(user_id)) as session:
            session.execute(_RAISE_FACT, {"id": fact_id, "raised": confidence, "source": source_channel})

    def create_global_fact(
        self, fact_id: str, claim: str, confidence: float, fact_source: str | None,
        source_channel: str, user_id: str | None = None, source_id: str | None = None,
    ) -> None:
        """Create the user's ``_global`` copy of a fact promoted from
        `source_channel`. With `source_id`, the copy keeps that fact's vector and the
        turn it was drawn from."""
        user = require_user(user_id)
        with user_scope(user) as session:
            session.execute(_CREATE_GLOBAL_FACT, {
                "user_id": user, "id": fact_id, "claim": claim,
                "claim_hash": compute_claim_hash(claim), "confidence": confidence,
                "fact_source": fact_source, "source_channel": source_channel, "source_id": source_id,
            })

    # -- procedural patterns, conversation ownership, backfills ------------------

    def successful_conversations_without_patterns(self) -> list[Any]:
        """Up to 20 conversations with a successful outcome whose tool pattern hasn't
        been extracted yet, oldest first: ``conversation_id``, ``user_id``,
        ``channel``, ``tools`` (in name order) and ``task_type``."""
        with system_scope() as session:
            return _rows(session, _PATTERN_SOURCES)

    def record_pattern_success(
        self, task_type: str, tools: list[str], description: str, embedding: list[float],
        conversation_id: str, user_id: str | None = None,
    ) -> None:
        """Count a success for the user's strategy (task type + tools) in the
        conversation's channel, creating it on first sight, link it to the
        conversation and mark the conversation done. Nothing is recorded for a
        conversation the user does not have, or for one already counted: a
        conversation counts once, however many runs read it."""
        user = require_user(user_id)
        sequence = texts(tools)
        with user_scope(user) as session:
            channel = session.execute(_UNCOUNTED_CONVERSATION, {"conversation_id": conversation_id}).scalar()
            if channel is None:
                return
            pattern = {"channel": channel, "task_type": task_type, "tools": sequence}
            session.execute(_ONE_PATTERN_AT_A_TIME, {
                "pattern": "\x1f".join(("strategy", user, channel, task_type, *sequence)),
            })
            strategy_id = session.execute(_FIND_PATTERN, pattern).scalar()
            if strategy_id is None:
                strategy_id = str(uuid4())
                session.execute(_CREATE_PATTERN, {
                    **pattern, "user_id": user, "id": strategy_id, "description": description,
                    "embedding": vector_literal(embedding),
                    "embedder": embedder_name() if embedding is not None else None,
                })
            else:
                session.execute(_COUNT_PATTERN, {"id": strategy_id})
            session.execute(_PATTERN_SUCCEEDED, {
                "user_id": user, "id": strategy_id, "conversation_id": conversation_id, "channel": channel,
            })
            session.execute(_PATTERNS_EXTRACTED, {"conversation_id": conversation_id})

    def owner_of_conversation(self, conversation_id: str) -> str | None:
        """The id of the user who owns the conversation. None if nobody does, or if
        two users hold a conversation with that id: the id alone then names neither."""
        with system_scope() as session:
            owners = [row.user_id for row in session.execute(_OWNERS, {"conversation_id": conversation_id})]
        return owners[0] if len(owners) == 1 else None

    def entities_missing_embeddings(self, limit: int) -> list[Any]:
        """Up to `limit` entities stored without a vector, each with its owner:
        ``user_id``, ``id``, ``name``, ``description``, ``type``."""
        with system_scope() as session:
            return _rows(session, _ENTITIES_WITHOUT_VECTOR, {"limit": max(0, int(limit))})

    def set_entity_embeddings(self, items: list[dict[str, Any]]) -> None:
        """Write ``{user_id, id, embedding}`` rows onto their entities. Every row
        names its owner."""
        given = [
            {"user_id": require_user(item.get("user_id")), "id": item["id"],
             "embedding": vector_literal(item["embedding"])}
            for item in items
        ]
        if not given:
            return
        with system_scope() as session:
            session.execute(_SET_ENTITY_VECTORS, {"items": json.dumps(given), "embedder": embedder_name()})

    def turns_missing_embeddings(self, limit: int) -> list[Any]:
        """Up to `limit` turns that have text and were stored without a vector,
        newest first, each with its owner: ``user_id``, ``id``, ``content``. A
        turn is stored whether or not it could be embedded; this is how it is
        found again to be given its vector. A turn the current embedder was
        asked for and could not take (`mark_turns_refused`) is left out; under
        another embedder it is found again."""
        with system_scope() as session:
            return _rows(session, _TURNS_WITHOUT_VECTOR, {
                "limit": max(0, int(limit)), "embedder": embedder_name(),
            })

    def turn_vector_size(self) -> int | None:
        """The number of values a turn's vector has to have: the size the
        ``memory_turns.embedding`` column was built with, asked of the column, or
        None for a column that takes any size."""
        with system_scope() as session:
            size = session.execute(_TURN_VECTOR_SIZE).scalar()
        return None if size is None or int(size) < 0 else int(size)

    def set_turn_embeddings(self, items: list[dict[str, Any]]) -> None:
        """Write ``{user_id, id, embedding}`` rows onto their turns, where a turn
        still has no vector, and name the model that made them; a vector written
        onto a turn marked refused replaces the mark. A vector of another size
        than the column takes is not written, and raises nothing. Every row names
        its owner."""
        given = [
            {"user_id": require_user(item.get("user_id")), "id": item["id"],
             "embedding": vector_literal(item["embedding"])}
            for item in items
        ]
        if not given:
            return
        with system_scope() as session:
            session.execute(_SET_TURN_VECTORS, {"items": json.dumps(given), "embedder": embedder_name()})

    def mark_turns_refused(self, items: list[dict[str, Any]]) -> None:
        """Record that the current embedder was asked for the text of each of the
        ``{user_id, id}`` turns and could not take it, where a turn still has no
        vector: the row names that embedder and keeps no vector, and
        `turns_missing_embeddings` passes it over while that embedder is in use.
        Every row names its owner."""
        given = [{"user_id": require_user(item.get("user_id")), "id": item["id"]} for item in items]
        if not given:
            return
        with system_scope() as session:
            session.execute(_MARK_TURNS_REFUSED, {"items": json.dumps(given), "embedder": embedder_name()})

    def orphan_facts(self, cap: int) -> list[Any]:
        """Up to `cap` live facts that are about no entity, across all users:
        ``fact_id``, ``claim``, ``user_id``, ``channel``."""
        with system_scope() as session:
            return _rows(session, _ORPHAN_FACTS, {"cap": max(0, int(cap))})

    def link_fact_to_entities(
        self, fact_id: str, entity_ids: list[str], user_id: str | None = None,
    ) -> None:
        """Record that the user's fact is about the user's entities (the backfill's
        name match). Said again, a link is not made twice."""
        user = require_user(user_id)
        ids = texts(entity_ids)
        if not ids:
            return
        with user_scope(user) as session:
            session.execute(_LINK_BACKFILL, {
                "fact_id": fact_id, "entity_ids": ids,
                "props": json.dumps({"method": "backfill_namematch"}),
            })

    # -- the sweep's discovery ----------------------------------------------------

    def conversation_census(self) -> list[Any]:
        """The 20 most recently started conversations with their ``consolidated``
        mark and ``turn_count``, for the sweep's debug log."""
        with system_scope() as session:
            return _rows(session, _CENSUS)

    def pending_user_conversations(self, only_conversation_id: str | None) -> list[Any]:
        """The 10 most recently started conversations with user turns not yet
        consolidated: ``conversation_id``, ``user_id``, ``channel``, ``agent_id`` and
        ``turns`` (``id``, ``content`` and ``responder_agent_id``, the agent of the
        turn that follows, in turn order). Only the unmarked user turns are
        collected. `only_conversation_id` restricts the search to one conversation."""
        with system_scope() as session:
            return _rows(session, _PENDING_USER, {"only": only_conversation_id})

    def pending_assistant_conversations(self, only_conversation_id: str | None) -> list[Any]:
        """The 10 most recently started conversations, with an agent, whose assistant
        turns aren't yet consolidated: ``conversation_id``, ``user_id``, ``channel``,
        ``agent_id`` and ``turns`` (``content``, ``id``, ``agent_id``, in turn order).
        Only the unmarked assistant turns are collected."""
        with system_scope() as session:
            return _rows(session, _PENDING_ASSISTANT, {"only": only_conversation_id})

    # -- entity maintenance, the agent-attribution backfill, the harnesses ---------

    @contextmanager
    def entity_maintenance(self) -> Iterator[EntityMaintenance]:
        """One transaction for entity dedupe and merge (`EntityMaintenance`),
        across every user. Nothing persists unless the caller calls ``commit()``;
        leaving the block any other way, including by an exception, rolls the
        transaction back."""
        from .entity_maintenance import EntityMaintenance

        with system_scope() as session:
            try:
                yield EntityMaintenance(session)
            finally:
                # The scope commits on a clean exit: leave it nothing to commit.
                session.rollback()

    def generic_agent_fact_candidates(self, channel: str) -> list[Any]:
        """Facts in `channel`, from every user, whose claim starts with a generic
        "agent" or "the agent" (a cheap prefilter; the caller decides): ``id``,
        ``claim``, ``user_id``."""
        with system_scope() as session:
            return _rows(session, _GENERIC_AGENT_FACTS, {"channel": channel})

    def attribute_fact_to_agent(
        self, fact_id: str, claim: str, claim_hash: str, agent_entity_id: str,
        user_id: str | None = None,
    ) -> None:
        """Rewrite the claim (and its hash) of the user's fact to name the agent, and
        link the fact to the user's entity for that agent. Re-running adds no second
        link."""
        with user_scope(require_user(user_id)) as session:
            session.execute(_REWRITE_CLAIM, {"fact_id": fact_id, "claim": claim, "claim_hash": claim_hash})
            session.execute(_LINK_AGENT, {"fact_id": fact_id, "entity_id": agent_entity_id})

    def eval_harness(self) -> EvalHarness:
        """Seeding, readouts and wipes for ``eval_consolidation``, ``eval_recall`` and
        ``debug_attribution`` (`EvalHarness`). What it does for one user runs in
        that user's scope; the way across users, for the rest, is handed to it here."""
        from .eval_harness import EvalHarness

        return EvalHarness(system_scope)
