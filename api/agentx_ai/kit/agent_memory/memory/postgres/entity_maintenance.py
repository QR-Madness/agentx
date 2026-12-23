"""Entity dedupe and merge on PostgreSQL, in one transaction the caller commits or
rolls back.

The twin of ``memory/entity_maintenance.py``. Same public methods and the same
shapes back; what it does differently, it does on purpose (Decisions.md ADR-22):

- **An id belongs to its user.** Every row a scan returns names its owner, and
  every read or write of one entity, or of one group, takes that owner. The graph
  found an entity by id alone.
- **Neighbors are the owner's own.** The graph asked the index for the nearest
  entities of every user and left the caller to drop the others, so a user with
  few entities could find its real neighbors crowded out. Here the search is
  among the owner's entities, and exact when they are few.
- **A relationship is moved, or folded.** The edges table holds one row per
  relationship (its two ends, its kind and its predicate), so a relationship of a
  duplicate that the survivor already has is folded into that one as it is moved.
  Of the two, the more confident is kept whole: its confidence, the channel it
  was asserted in, what else it carries and when it was made. The survivor's own
  stays when the duplicate's is no stronger. The graph moves every one and
  collapses the doubles afterwards, to the same end. Nothing is left to collapse
  here: ``collapse_parallel_relationships`` says how many of the survivor's
  relationships took one in and are still there (one that pointed at a later
  duplicate of the same group went with that duplicate, on both stores).
- **Owning an entity is a column, not a relationship.** On the graph the owner's
  ``HAS_ENTITY`` edge moves with the duplicate's other relationships and then
  makes one more double to collapse. So for the same merge the graph reports one
  more relationship rewritten for each duplicate, and one more set collapsed for
  each survivor. A relationship of a duplicate with itself is not moved either;
  the graph moves it, counts it, and deletes it with the duplicate.
- **An Agent is never merged, and the store says so.** The graph trusted its
  caller to leave Agent entities out (INV-3: ``agent_id`` is durable identity).
  Here the merge refuses one.
- **Groups come in a fixed order,** and so do the members of a group whose
  salience, access count and age are all equal (by id). The graph left both to
  chance.
- **A promoted copy takes no part.** A user's ``_global`` copy of a promoted
  entity has the name, the type and the vector of the entity it came from, and
  here it has the same owner too (``memory/postgres/cross_user.py``). Every scan
  would pair the two: the cross-channel pass would fold the source into its
  copy, and the semantic pass the copy into its source, which the next promotion
  would then make again. So the scans, the count and the neighbor search leave
  promoted copies out (``promoted_at`` is set), and what becomes of a copy stays
  with promotion. The graph's copy has no owner and no vector, so no scan of one
  user's entities returns it there either; a scan of every user's groups the
  ownerless copies among themselves.

Everything runs in the system scope on one session, so a dry run over every user
rolls back as a whole. Every statement that touches one user's rows names that
user. The class is reachable only through ``PgCrossUserStore.entity_maintenance()``,
which is the one place the system scope is entered.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from ..entity_maintenance import EntityMaintenance
from . import nearest_rows, require_user, similarity, texts

# Who survives a merge: the most salient, then the most recalled, then the oldest.
# The id settles what is left, so a run can be repeated.
_SURVIVOR_FIRST = "salience DESC, access_count DESC, first_seen ASC, id ASC"
# The same, with a `_global` copy ahead of any channel's.
_GLOBAL_FIRST = f"(channel = '_global') DESC, {_SURVIVOR_FIRST}"


def _group_columns(order: str) -> str:
    """A merge group's fields, in `order` (the caller's constant, never input)."""
    return f"""
       array_agg(id ORDER BY {order}) AS ids,
       array_agg(name ORDER BY {order}) AS names,
       jsonb_agg(to_jsonb(aliases) ORDER BY {order}) AS alias_lists,
       array_agg(description ORDER BY {order}) AS descriptions,
       array_agg(access_count ORDER BY {order}) AS access_counts"""


# A None filter spans every user, or every channel.
_OF_USER = "(CAST(:user_id AS text) IS NULL OR user_id = :user_id)"
_IN_CHANNEL = "(CAST(:channel AS text) IS NULL OR channel = :channel)"
# What promotion made is promotion's to keep (see the module docstring).
_NOT_A_COPY = "promoted_at IS NULL"
# Who may be merged: never an Agent (INV-3), never a promoted copy.
_A_CANDIDATE = f"type <> 'Agent' AND {_NOT_A_COPY}"

_IN_CHANNEL_GROUPS = text(f"""
    SELECT user_id, channel, lower(name) AS key,{_group_columns(_SURVIVOR_FIRST)}
      FROM memory_entities
     WHERE {_A_CANDIDATE} AND {_OF_USER} AND {_IN_CHANNEL}
     GROUP BY user_id, channel, lower(name)
    HAVING count(*) > 1
     ORDER BY user_id, channel, key
""")  # noqa: S608 — built from this module's constants; values are bound

_CROSS_CHANNEL_GROUPS = text(f"""
    SELECT user_id, lower(name) AS key,
           array_agg(channel ORDER BY {_GLOBAL_FIRST}) AS channels,{_group_columns(_GLOBAL_FIRST)}
      FROM memory_entities
     WHERE {_A_CANDIDATE} AND {_OF_USER}
     GROUP BY user_id, lower(name)
    HAVING count(*) > 1
     ORDER BY user_id, key
""")  # noqa: S608 — as above

_COUNT_UNEMBEDDED = text(f"""
    SELECT count(*) FROM memory_entities
     WHERE embedding IS NULL AND {_NOT_A_COPY} AND {_OF_USER}
""")  # noqa: S608 — as above

# The vector comes back as a list of numbers, as the graph gives it.
_EMBEDDED = text(f"""
    SELECT id, name, type, user_id, CAST(embedding AS real[]) AS embedding
      FROM memory_entities
     WHERE embedding IS NOT NULL AND {_A_CANDIDATE} AND {_OF_USER} AND {_IN_CHANNEL}
     ORDER BY user_id, id
""")  # noqa: S608 — as above

_GROUP_FIELDS = text(f"""
    SELECT COALESCE(array_agg(id ORDER BY {_SURVIVOR_FIRST}), '{{}}') AS ids,
           COALESCE(array_agg(name ORDER BY {_SURVIVOR_FIRST}), '{{}}') AS names,
           COALESCE(jsonb_agg(to_jsonb(aliases) ORDER BY {_SURVIVOR_FIRST}), '[]') AS alias_lists,
           COALESCE(array_agg(description ORDER BY {_SURVIVOR_FIRST}), '{{}}') AS descriptions,
           COALESCE(array_agg(access_count ORDER BY {_SURVIVOR_FIRST}), '{{}}') AS access_counts
      FROM memory_entities
     WHERE user_id = :user_id AND id = ANY(CAST(:ids AS text[]))
""")  # noqa: S608 — as above

_APPLY_SURVIVOR_FIELDS = text("""
    UPDATE memory_entities
       SET aliases = CAST(:aliases AS text[]),
           description = COALESCE(description, :description),
           access_count = :access_count,
           last_accessed = NOW()
     WHERE user_id = :user_id AND id = :survivor_id
""")

_THE_PAIR = text("""
    SELECT id, type FROM memory_entities
     WHERE user_id = :user_id AND id IN (:survivor_id, :dup_id)
""")

# A duplicate's relationships, one direction at a time. `near` is the end that is
# the duplicate and becomes the survivor; `far` is the other end, which stays. A
# relationship between the two (or of the duplicate with itself) is not moved: it
# would join the survivor to itself, and it goes when the duplicate does.
_DIRECTIONS = (("dst", "src"), ("src", "dst"))


def _of_duplicate(near: str, far: str) -> str:
    return (
        f"gone.user_id = :user_id AND gone.{near}_type = 'entity' AND gone.{near}_id = :dup_id "
        f"AND NOT (gone.{far}_type = 'entity' AND gone.{far}_id IN (:survivor_id, :dup_id))"
    )


# No confidence counts as none at all, as the graph's collapse has it.
_GONE_IS_STRONGER = "COALESCE(gone.confidence, 0) > COALESCE(kept.confidence, 0)"


def _the_stronger(column: str) -> str:
    return f"{column} = CASE WHEN {_GONE_IS_STRONGER} THEN gone.{column} ELSE kept.{column} END"


def _fold(near: str, far: str) -> Any:
    """The survivor already has this relationship: of the two, the more confident
    is kept whole (the survivor's own, when the duplicate's is no stronger). Says
    which of the survivor's relationships took one in."""
    return text(f"""
        UPDATE memory_edges AS kept
           SET {_the_stronger('confidence')}, {_the_stronger('channel')},
               {_the_stronger('props')}, {_the_stronger('created_at')}
          FROM memory_edges AS gone
         WHERE {_of_duplicate(near, far)}
           AND kept.user_id = gone.user_id AND kept.rel = gone.rel
           AND kept.predicate = gone.predicate
           AND kept.{far}_type = gone.{far}_type AND kept.{far}_id = gone.{far}_id
           AND kept.{near}_type = 'entity' AND kept.{near}_id = :survivor_id
        RETURNING kept.src_type, kept.src_id, kept.rel, kept.predicate, kept.dst_type, kept.dst_id
    """)  # noqa: S608 — column names come from _DIRECTIONS; values are bound


def _move(near: str, far: str) -> Any:
    """The survivor does not have it: the relationship becomes the survivor's."""
    ends = {
        f"{near}_type": "'entity'", f"{near}_id": ":survivor_id",
        f"{far}_type": f"gone.{far}_type", f"{far}_id": f"gone.{far}_id",
    }
    return text(f"""
        WITH moved AS (
            INSERT INTO memory_edges
                (user_id, src_type, src_id, rel, predicate, dst_type, dst_id,
                 channel, confidence, props, created_at)
            SELECT gone.user_id, {ends['src_type']}, {ends['src_id']}, gone.rel, gone.predicate,
                   {ends['dst_type']}, {ends['dst_id']},
                   gone.channel, gone.confidence, gone.props, gone.created_at
              FROM memory_edges AS gone
             WHERE {_of_duplicate(near, far)}
            ON CONFLICT (user_id, src_type, src_id, rel, predicate, dst_type, dst_id) DO NOTHING
            RETURNING 1
        )
        SELECT count(*) FROM moved
    """)  # noqa: S608 — as above


_FOLD = {near: _fold(near, far) for near, far in _DIRECTIONS}
_MOVE = {near: _move(near, far) for near, far in _DIRECTIONS}

# The edges the duplicate still has go with it (the `memory_detach_edges` trigger).
_DELETE_DUPLICATE = text("DELETE FROM memory_entities WHERE user_id = :user_id AND id = :dup_id")

_RELATIONSHIPS_OF = text("""
    SELECT src_type, src_id, rel, predicate, dst_type, dst_id
      FROM memory_edges
     WHERE user_id = :user_id
       AND ((src_type = 'entity' AND src_id = :survivor_id)
            OR (dst_type = 'entity' AND dst_id = :survivor_id))
""")


def _rows(session: Session, statement: Any, params: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(row) for row in session.execute(statement, params).mappings()]


class PgEntityMaintenance(EntityMaintenance):
    """Dedupe scans and the merge over one open transaction, on PostgreSQL. See the
    module docstring for what differs from the graph on purpose. Obtain it from
    ``PgCrossUserStore.entity_maintenance()``."""

    def __init__(self, session: Session) -> None:
        self._session = session
        # The survivor's relationships that took in one of a duplicate's, by
        # survivor, since `collapse_parallel_relationships` last asked.
        self._took_in: dict[tuple[str, str], set[tuple[Any, ...]]] = {}

    def commit(self) -> None:
        """Make every change in the transaction permanent."""
        self._session.commit()

    def rollback(self) -> None:
        """Discard every change in the transaction (a dry run ends here)."""
        self._session.rollback()
        self._took_in.clear()

    # -- candidate discovery -------------------------------------------------------

    def in_channel_groups(self, user_id: str | None, channel: str | None) -> list[Any]:
        """Non-Agent entities sharing a lowercased name within one user's channel,
        survivor first (highest salience, then access count, then earliest seen):
        ``user_id``, ``channel``, ``key``, ``ids``, ``names``, ``alias_lists``,
        ``descriptions``, ``access_counts``. A None filter spans every user or
        channel."""
        return _rows(self._session, _IN_CHANNEL_GROUPS, {"user_id": user_id, "channel": channel})

    def cross_channel_groups(self, user_id: str | None) -> list[Any]:
        """Non-Agent entities sharing a lowercased name across one user's channels,
        survivor first (``_global`` first, then as for in-channel groups): ``user_id``,
        ``key``, ``ids``, ``channels``, ``names``, ``alias_lists``, ``descriptions``,
        ``access_counts``. A None user spans every user."""
        return _rows(self._session, _CROSS_CHANNEL_GROUPS, {"user_id": user_id})

    def count_unembedded(self, user_id: str | None) -> int:
        """Entities without an embedding, which the semantic pass can't see
        (promoted copies apart: it does not look at those)."""
        return int(self._session.execute(_COUNT_UNEMBEDDED, {"user_id": user_id}).scalar_one())

    def embedded_entities(self, user_id: str | None, channel: str | None) -> list[Any]:
        """Embedded, non-Agent entities: ``id``, ``name``, ``type``, ``user_id``,
        ``embedding``. A None filter spans every user or channel."""
        return _rows(self._session, _EMBEDDED, {"user_id": user_id, "channel": channel})

    def semantic_neighbors(
        self, entity_id: str, embedding: list[float], k: int, user_id: str | None = None,
    ) -> list[Any]:
        """The owner's `k` entities nearest `embedding`, the entity itself and any
        promoted copy left out, nearest first: ``id``, ``name``, ``type``,
        ``user_id``, ``score`` (the graph's scale: 1 is identical). The caller
        filters by type and score."""
        user = require_user(user_id)
        nearest = nearest_rows(
            self._session,
            table="memory_entities",
            columns="id, name, type, user_id",
            where=f"AND user_id = :user_id AND id <> :entity_id AND {_NOT_A_COPY}",
            params={"user_id": user, "entity_id": entity_id},
            embedding=embedding,
            limit=k,
        )
        return [
            {"id": row["id"], "name": row["name"], "type": row["type"],
             "user_id": row["user_id"], "score": similarity(row["distance"])}
            for row in nearest
        ]

    def group_fields(self, ids: list[str], user_id: str | None = None) -> Any | None:
        """One merge group's fields, survivor first (as for in-channel groups):
        ``ids``, ``names``, ``alias_lists``, ``descriptions``, ``access_counts``.
        The lists are empty when the owner has none of the ids."""
        found = self._session.execute(
            _GROUP_FIELDS, {"user_id": require_user(user_id), "ids": texts(ids)},
        ).mappings().one()
        return dict(found)

    # -- the merge -----------------------------------------------------------------

    def apply_survivor_fields(
        self, survivor_id: str, merged_aliases: list[str], merged_description: Any,
        merged_access_count: int, user_id: str | None = None,
    ) -> None:
        """Fold the group's aliases, description (kept if the survivor has one) and
        access count into the survivor."""
        self._session.execute(_APPLY_SURVIVOR_FIELDS, {
            "user_id": require_user(user_id),
            "survivor_id": survivor_id,
            "aliases": texts(merged_aliases),
            "description": merged_description if isinstance(merged_description, str) else None,
            "access_count": int(merged_access_count),
        })

    def rewrite_and_delete_duplicate(
        self, survivor_id: str, dup_id: str, user_id: str | None = None,
    ) -> int:
        """Give every relationship of the duplicate to the survivor, then delete the
        duplicate. Returns how many relationships the survivor was given, the ones
        it already had included. Nothing happens, and 0 comes back, unless the
        owner has both entities and they are two. An Agent entity on either side
        is refused (INV-3)."""
        user = require_user(user_id)
        pair = {"user_id": user, "survivor_id": survivor_id, "dup_id": dup_id}
        found = {row["id"]: row["type"] for row in _rows(self._session, _THE_PAIR, pair)}
        if survivor_id == dup_id or len(found) != 2:
            return 0
        if "Agent" in found.values():
            raise ValueError("an Agent entity is never merged: agent_id is durable identity (INV-3)")

        given = 0
        took_in = self._took_in.setdefault((user, survivor_id), set())
        for near, _far in _DIRECTIONS:
            # Fold first: what is left to move then meets nothing of the survivor's.
            folded = [tuple(row) for row in self._session.execute(_FOLD[near], pair)]
            took_in.update(folded)
            given += len(folded) + int(self._session.execute(_MOVE[near], pair).scalar_one())
        self._session.execute(_DELETE_DUPLICATE, pair)
        return given

    def collapse_parallel_relationships(self, survivor_id: str, user_id: str | None = None) -> int:
        """How many of the survivor's relationships took in one or more of its
        duplicates' since this was last asked, and are still there: the sets of
        parallel relationships the graph collapses, its ownership edge apart.
        Nothing is collapsed here, because the table cannot hold the same
        relationship twice."""
        user = require_user(user_id)
        took_in = self._took_in.pop((user, survivor_id), None)
        if not took_in:
            return 0
        # One that pointed at a later duplicate of the group went with it.
        there = self._session.execute(_RELATIONSHIPS_OF, {"user_id": user, "survivor_id": survivor_id})
        return len(took_in & {tuple(row) for row in there})
