"""Episodic memory - conversation history storage and retrieval."""

import logging
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast

from sqlalchemy import text
from typing import LiteralString

from ..models import Turn
from ..connections import Neo4jConnection, get_postgres_session
from ..query_utils import CypherFilterBuilder, convert_record_datetimes
from . import turn_log

if TYPE_CHECKING:
    from ..audit import MemoryAuditLogger

logger = logging.getLogger(__name__)


class EpisodicMemory:
    """Handles storage and retrieval of conversation history."""

    def __init__(self, audit_logger: MemoryAuditLogger | None = None):
        """Initialize episodic memory.

        Args:
            audit_logger: Optional audit logger for operation tracking.
        """
        self._audit_logger = audit_logger

    def store_turns(
        self, turns: Sequence[Turn], user_id: str | None = None, channel: str = "_global",
        agent_id: str | None = None,
    ) -> list[Turn]:
        """Store the turns of one conversation: the transcript first, then the graph.

        The transcript rows are appended and committed in one PostgreSQL
        transaction (``turn_log.append``). That commit is what stores the turns:
        this raises only when it cannot be made, and then nothing was written in
        either place. Each turn is then written to the graph (`store_turn`), best
        effort: a graph write that fails is logged, and that turn stays in the
        transcript alone.

        A turn the transcript holds already, in this conversation, is given back
        at the place it holds and written to the graph if the graph does not hold
        it yet (``turn_log.append``, `store_turn`): the same turns stored again
        are stored once.

        **The position a turn arrives with is ignored.** Places are allocated
        under the conversation's lock, after the highest the conversation holds
        in the transcript or on the graph. Returns the turns, each with its final
        ``index``.

        Args:
            turns: Turns of one conversation, in the order they are to be stored
            user_id: The user whose turns they are (required)
            channel: Memory channel
            agent_id: Agent identifier for self-memory channel tracking
        """
        turns = list(turns)
        if not turns:
            return []
        conversation_id = turns[0].conversation_id
        with get_postgres_session() as session:
            turn_log.append(
                session, turns, user_id=user_id, channel=channel,
                floor=lambda: self._highest_position(conversation_id),
            )
        for turn in turns:
            try:
                self.store_turn(turn, user_id=user_id, channel=channel, agent_id=agent_id)
            except Exception as error:  # noqa: BLE001 — the turn is stored: its transcript row has committed
                logger.error(
                    "Turn %s (position %s of conversation %s) is in the transcript and was "
                    "not written to the graph: %s",
                    turn.id, turn.index, turn.conversation_id, error,
                )
        return turns

    def _highest_position(self, conversation_id: str) -> int | None:
        """The highest place a turn of the conversation holds on the graph. None
        when it holds none, or when the graph cannot be read, which is logged:
        the transcript's own highest place then orders the turns alone."""
        try:
            with Neo4jConnection.session() as session:
                record = session.run(
                    "MATCH (c:Conversation {id: $conv_id})-[:HAS_TURN]->(t:Turn) "
                    "RETURN max(t.index) AS highest",
                    conv_id=conversation_id,
                ).single()
            highest = record["highest"] if record else None
            return None if highest is None else int(highest)
        except Exception as error:  # noqa: BLE001 — best effort, as the graph write is
            logger.warning(
                "Could not read the graph's highest turn position of conversation %s: %s",
                conversation_id, error,
            )
            return None

    def store_turn(self, turn: Turn, user_id: str | None = None, channel: str = "_global", agent_id: str | None = None) -> None:
        """
        Write one turn to the graph, at the position it names (``turn.index``).

        This is the projection alone: the transcript is not written, and no
        position is allocated. `store_turns` is the way to store a turn. A turn
        the conversation holds on the graph already (by its id) is left as it
        is, so the same turn written again adds nothing.

        Args:
            turn: Turn object to write
            user_id: User ID for linking
            channel: Memory channel
            agent_id: Agent identifier for self-memory channel tracking
        """
        with Neo4jConnection.session() as session:
            session.run("""
                MERGE (c:Conversation {id: $conv_id})
                ON CREATE SET c.started_at = datetime(),
                              c.user_id = $user_id,
                              c.channel = $channel
                // Set agent_id if provided (first turn wins)
                FOREACH (_ IN CASE WHEN $agent_id IS NOT NULL AND c.agent_id IS NULL THEN [1] ELSE [] END |
                    SET c.agent_id = $agent_id
                )

                // A turn the conversation holds already is left as it is.
                WITH c
                WHERE NOT EXISTS { MATCH (c)-[:HAS_TURN]->(:Turn {id: $turn_id}) }
                CREATE (t:Turn {
                    id: $turn_id,
                    index: $index,
                    timestamp: datetime($timestamp),
                    role: $role,
                    content: $content,
                    embedding: $embedding,
                    token_count: $token_count,
                    channel: $channel,
                    user_id: $user_id,
                    agent_id: $turn_agent_id,
                    agent_name: $turn_agent_name
                })

                MERGE (c)-[:HAS_TURN]->(t)

                // Link user to conversation
                WITH c, t
                MERGE (u:User {id: $user_id})
                MERGE (u)-[:HAS_CONVERSATION]->(c)

                // Link to previous turn if exists
                WITH c, t
                OPTIONAL MATCH (c)-[:HAS_TURN]->(prev:Turn)
                WHERE prev.index = $index - 1
                FOREACH (_ IN CASE WHEN prev IS NOT NULL THEN [1] ELSE [] END |
                    MERGE (prev)-[:FOLLOWED_BY]->(t)
                )

                // Record the producing agent's participation (Phase 16.5).
                // One AgentParticipant per (agent, conversation), maintained live.
                WITH c
                FOREACH (_ IN CASE WHEN $turn_agent_id IS NOT NULL THEN [1] ELSE [] END |
                    MERGE (ap:AgentParticipant {id: $conv_id + ':' + $turn_agent_id})
                    ON CREATE SET ap.conversation_id = $conv_id,
                                  ap.agent_id = $turn_agent_id,
                                  ap.agent_name = $turn_agent_name,
                                  ap.user_id = $user_id,
                                  ap.channel = $channel,
                                  ap.first_seen = datetime()
                    // Keep the display name current (renames win) without
                    // clobbering it when a turn arrives without one.
                    ON MATCH SET ap.agent_name =
                        coalesce($turn_agent_name, ap.agent_name)
                    MERGE (ap)-[:PARTICIPATED_IN]->(c)
                )
            """,
                conv_id=turn.conversation_id,
                turn_id=turn.id,
                index=turn.index,
                timestamp=turn.timestamp.isoformat(),
                role=turn.role,
                content=turn.content,
                embedding=turn.embedding,
                token_count=turn.token_count,
                user_id=user_id,
                channel=channel,
                agent_id=agent_id,
                turn_agent_id=turn.agent_id,
                turn_agent_name=(turn.metadata or {}).get("agent_name"),
            )

    def get_conversation_agent_ids(self, conversation_id: str) -> list[str]:
        """Return the distinct producing-agent ids recorded for a conversation.

        Reads the PostgreSQL ``conversation_logs.agent_id`` column (the Phase
        16.1 attribution source of truth), so the result survives process
        restarts and detached chat runs. Assistant turns carry an agent_id;
        user/tool turns are NULL and excluded.
        """
        with get_postgres_session() as session:
            result = session.execute(text("""
                SELECT DISTINCT agent_id
                FROM conversation_logs
                WHERE conversation_id = :conv_id AND agent_id IS NOT NULL
            """), {"conv_id": conversation_id})
            return [row[0] for row in result if row[0]]

    def get_conversation_roster(
        self, conversation_id: str, user_id: str | None = None,
    ) -> list[dict[str, str]]:
        """Return the agents that produced turns in a conversation as a roster.

        ``user_id`` is the conversation's owner. The graph finds the roster by
        conversation id alone and ignores it; the PostgreSQL twin needs it.

        Each entry is ``{"agent_id": ..., "name": ...}``. The ``name`` is the
        display name stamped onto :class:`AgentParticipant` at write-time (the
        kit has no access to ``ProfileManager``); it falls back to the agent_id
        when a name was never recorded. Used to attribute facts to specific
        agents by name (prose) while keeping agent_id the source of truth.
        """
        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (ap:AgentParticipant {conversation_id: $conv_id})
                WHERE ap.agent_id IS NOT NULL
                RETURN ap.agent_id AS agent_id,
                       coalesce(ap.agent_name, ap.agent_id) AS name
            """, conv_id=conversation_id)
            return [{"agent_id": r["agent_id"], "name": r["name"]} for r in result]

    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        user_id: str | None = None,
        time_window_hours: int | None = None,
        channel: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Search episodic memory by vector similarity.

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            user_id: Filter by user ID
            time_window_hours: Filter by time window (must be positive, max 8760 = 1 year)
            channel: Filter by channel (searches channel + _global)

        Returns:
            List of matching turns
        """
        with Neo4jConnection.session() as session:
            # Build filters using utilities
            turn_filters = CypherFilterBuilder("t")
            turn_filters.add_time_filter(time_window_hours).add_channel_filter(channel)

            conv_filters = CypherFilterBuilder("c")
            conv_filters.add_user_filter(user_id)

            result = session.run(
                cast(LiteralString, f"""
                CALL db.index.vector.queryNodes('turn_embeddings', $k, $embedding)
                YIELD node AS t, score
                MATCH (c:Conversation)-[:HAS_TURN]->(t)
                WHERE true {turn_filters.build_inline()} {conv_filters.build_inline()}
                RETURN t.id AS id,
                       t.content AS content,
                       t.role AS role,
                       t.timestamp AS timestamp,
                       t.channel AS channel,
                       c.id AS conversation_id,
                       score
                ORDER BY score DESC
            """),
                k=top_k * 2,  # Over-fetch for filtering
                embedding=query_embedding,
                user_id=user_id,
                channel=channel
            )

            return [dict(record) for record in result][:top_k]

    def get_conversation(
        self,
        conversation_id: str,
        user_id: str | None = None,
        channel: str | None = None
    ) -> list[Turn]:
        """
        Get all turns in a conversation.

        Args:
            conversation_id: Conversation ID
            user_id: Filter by user ID (security check)
            channel: Filter by channel (searches channel + _global)

        Returns:
            List of Turn objects
        """
        with Neo4jConnection.session() as session:
            # Build filters using utilities
            conv_filters = CypherFilterBuilder("c")
            conv_filters.add_user_filter(user_id)

            turn_filters = CypherFilterBuilder("t")
            turn_filters.add_channel_filter(channel)

            result = session.run(
                cast(LiteralString, f"""
                MATCH (c:Conversation {{id: $conv_id}})-[:HAS_TURN]->(t:Turn)
                WHERE true {conv_filters.build_inline()} {turn_filters.build_inline()}
                RETURN t
                ORDER BY t.index
            """), conv_id=conversation_id, user_id=user_id, channel=channel)

            return [Turn(**dict(record["t"])) for record in result]

    def delete_conversation(self, conversation_id: str, user_id: str | None = None) -> dict[str, int]:
        """Delete a conversation node and its turns, by id. Returns the counts
        (``turns``, ``conversation``). The PostgreSQL log, Redis and sidecars are the
        caller's to clear.

        ``user_id`` is the conversation's owner. The graph deletes by id alone and
        ignores it; the PostgreSQL twin deletes only that user's conversation."""
        deleted = {"turns": 0, "conversation": 0}
        with Neo4jConnection.session() as session:
            # Delete turns linked to this conversation. Collected first, so the
            # count is of all of them: grouped by turn it was 1 per row, and a
            # conversation of any length reported one turn deleted.
            result = session.run("""
                MATCH (c:Conversation {id: $conv_id})-[:HAS_TURN]->(t:Turn)
                WITH collect(t) AS turns
                FOREACH (t IN turns | DETACH DELETE t)
                RETURN size(turns) AS cnt
            """, conv_id=conversation_id)
            record = result.single()
            if record:
                deleted["turns"] = record["cnt"] or 0

            # Delete the conversation node itself
            result = session.run("""
                MATCH (c:Conversation {id: $conv_id})
                DETACH DELETE c
                RETURN count(c) AS cnt
            """, conv_id=conversation_id)
            record = result.single()
            if record:
                deleted["conversation"] = record["cnt"] or 0
        return deleted

    def get_conversation_turns(
        self,
        conversation_id: str,
        user_id: str,
        limit: int = 3,
        order: str = "desc"
    ) -> list[dict[str, Any]]:
        """
        Get the last N turns from a specific conversation.

        Used for always-include recent context retrieval.

        Args:
            conversation_id: Conversation ID
            user_id: User ID (required for security)
            limit: Maximum number of turns to return
            order: "desc" for most recent first, "asc" for oldest first

        Returns:
            List of turn dictionaries with always_include flag
        """
        # Validate limit
        validated_limit = max(1, min(int(limit), 20))  # Cap at 20
        order_clause = "DESC" if order == "desc" else "ASC"

        with Neo4jConnection.session() as session:
            result = session.run(
                cast(LiteralString, f"""
                MATCH (u:User {{id: $user_id}})-[:HAS_CONVERSATION]->(c:Conversation {{id: $conv_id}})
                      -[:HAS_TURN]->(t:Turn)
                RETURN t
                ORDER BY t.index {order_clause}
                LIMIT $limit
            """), user_id=user_id, conv_id=conversation_id, limit=validated_limit)

            turns = []
            for record in result:
                turn_data = dict(record["t"])
                turn_data["conversation_id"] = conversation_id
                turns.append(turn_data)
            return turns

    def get_turn_by_id(
        self,
        turn_id: str,
        user_id: str,
    ) -> dict[str, Any] | None:
        """
        Get a single turn by ID plus its owning conversation, scoped to user.

        Used for fact provenance ("where did I learn this?"). Returns a dict with
        the turn fields and ``conversation_id``, or None if not found / not owned.
        """
        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (u:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation)
                      -[:HAS_TURN]->(t:Turn {id: $turn_id})
                RETURN t, c.id AS conversation_id
            """, user_id=user_id, turn_id=turn_id)

            record = result.single()
            if not record:
                return None
            turn_data = dict(record["t"])
            turn_data["conversation_id"] = record["conversation_id"]
            return convert_record_datetimes(turn_data)

    def get_turns_around(
        self,
        conversation_id: str,
        user_id: str,
        center_index: int,
        radius: int = 6,
    ) -> list[dict[str, Any]]:
        """Return turns whose index is within ``radius`` of ``center_index``, oldest
        first — the window of discussion around a specific turn (Slice 2 `read_thread`).
        User-scoped; radius bounded so a pull can't drag in an unbounded slice.
        """
        radius = max(0, min(int(radius), 20))
        lo = max(0, int(center_index) - radius)
        hi = int(center_index) + radius
        with Neo4jConnection.session() as session:
            result = session.run("""
                MATCH (u:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation {id: $conv_id})
                      -[:HAS_TURN]->(t:Turn)
                WHERE t.index >= $lo AND t.index <= $hi
                RETURN t
                ORDER BY t.index ASC
            """, user_id=user_id, conv_id=conversation_id, lo=lo, hi=hi)
            turns = []
            for record in result:
                turn_data = dict(record["t"])
                turn_data["conversation_id"] = conversation_id
                turns.append(convert_record_datetimes(turn_data))
            return turns

    def get_recent_turns(
        self,
        user_id: str,
        hours: int = 24,
        limit: int = 50,
        channel: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Get recent turns across all conversations.

        Args:
            user_id: User ID
            hours: Time window in hours (must be positive, max 8760 = 1 year)
            limit: Maximum number of results (capped to 500)
            channel: Filter by channel (searches channel + _global)

        Returns:
            List of turn dictionaries
        """
        # Validate hours and limit to prevent resource exhaustion
        validated_hours = max(1, min(int(hours), 8760))  # 1 hour to 1 year
        validated_limit = max(1, min(int(limit), 500))   # Cap at 500 results

        with Neo4jConnection.session() as session:
            # Build channel filter using utility
            turn_filters = CypherFilterBuilder("t")
            turn_filters.add_channel_filter(channel)

            result = session.run(
                cast(LiteralString, f"""
                MATCH (c:Conversation)-[:HAS_TURN]->(t:Turn)
                WHERE c.user_id = $user_id
                  AND t.timestamp > datetime() - duration('PT' + $hours + 'H')
                  {turn_filters.build_inline()}
                RETURN t.content AS content,
                       t.role AS role,
                       t.timestamp AS timestamp,
                       t.channel AS channel,
                       c.id AS conversation_id
                ORDER BY t.timestamp DESC
                LIMIT $limit
            """),
                user_id=user_id,
                hours=str(validated_hours),
                limit=validated_limit,
                channel=channel
            )

            return [dict(record) for record in result]
