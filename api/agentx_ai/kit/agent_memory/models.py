"""Data models for the agent memory system."""

import math
import re
from datetime import datetime, UTC
from hashlib import sha256
from typing import Any
from pydantic import BaseModel, Field, field_validator
from uuid import uuid4


# Distilled procedure triggers are stored condition-phrased and usually already
# lead with a condition word ("when presenting a recommendation"). Capitalize
# when they do; only prepend "When " when they don't — avoids the doubled
# "When when …" wart in rendered procedures. (Render-only; storage is untouched.)
_TRIGGER_CONDITION_LEAD = re.compile(
    r"^(when|whenever|before|after|while|if|once|upon|during|as)\b", re.IGNORECASE
)


def _prefix_trigger(trigger: str) -> str:
    """Headline form of a procedure trigger, de-doubling a leading condition word."""
    t = (trigger or "").strip()
    if not t:
        return t
    if _TRIGGER_CONDITION_LEAD.match(t):
        return t[0].upper() + t[1:]
    return f"When {t}"


def is_report(turn_id: Any) -> bool:
    """Whether a turn is a specialist's report (`streaming.persistence.build_work_order_report_turns`):
    it is stored among the user's turns, and the user said none of it."""
    return "user-wo-report" in str(turn_id)


def compute_claim_hash(claim: str) -> str:
    """
    Compute a hash of the normalized claim for duplicate detection.

    Normalizes by lowercasing and removing extra whitespace.
    Returns first 16 chars of SHA256 hash.
    """
    normalized = " ".join(claim.lower().split())
    return sha256(normalized.encode()).hexdigest()[:16]


def _utc_now():
    """Return current UTC time as timezone-aware datetime."""
    return datetime.now(UTC)


def storable_text(value: str) -> str:
    """`value` as PostgreSQL can hold it: without the NUL character, and with the
    replacement character where half of a surrogate pair stands alone.

    PostgreSQL holds no NUL in a text, and its driver refuses a text that carries
    one. Half of a surrogate pair (what is left of a character cut in two) has no
    encoding at all. Such a text (a tool's output read from a binary file, or cut
    at a length, say) could not be written: the turn would be missing from the
    transcript, and the tool call from its record.

    A text that needed no change comes back as the object it was."""
    if "\x00" in value:
        value = value.replace("\x00", "")
    if not value.isascii():
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            # Through UTF-16 a pair in two halves becomes its character, and a half
            # on its own the replacement character.
            value = value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return value


def storable_json(value: Any) -> Any:
    """A JSON value as PostgreSQL can hold it, through dicts (their keys as well),
    lists and tuples: a text as `storable_text` gives it, and null for NaN and the
    infinities, which JSON has no word for.

    What needed no change comes back as the object it was, so a caller's own dict
    or list stays the caller's. So does a value nested deeper than Python follows."""
    try:
        return _storable_json(value)
    except RecursionError:
        return value


def _storable_json(value: Any) -> Any:
    if isinstance(value, str):
        return storable_text(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        held: dict[Any, Any] = {}
        changed = False
        for key, item in value.items():
            new_key = storable_text(key) if isinstance(key, str) else key
            new_item = _storable_json(item)
            changed = changed or new_key is not key or new_item is not item
            held[new_key] = new_item
        return held if changed else value
    if isinstance(value, (list, tuple)):
        items = [_storable_json(item) for item in value]
        if all(new is old for new, old in zip(items, value, strict=True)):
            return value
        return items if isinstance(value, list) else tuple(items)
    return value


class Turn(BaseModel):
    """Represents a single conversation turn."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    conversation_id: str
    index: int
    timestamp: datetime = Field(default_factory=_utc_now)
    role: str  # 'user', 'assistant', 'system', 'tool'
    content: str
    embedding: list[float] | None = None
    token_count: int | None = None
    model: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    channel: str = "_global"
    # Docker-style agent_id of the producing agent (assistant turns only).
    # Enables multi-agent transcript reconstruction (Phase 16 — message
    # attribution).
    agent_id: str | None = None

    # Every writer of a turn but the import builds one, so this is where it is made
    # storable (the import does the same for the rows it writes). After validation,
    # so that a text given as bytes is covered as well.
    @field_validator("content", mode="after")
    @classmethod
    def _storable_content(cls, v: str) -> str:
        return storable_text(v)

    @field_validator("metadata", mode="after")
    @classmethod
    def _storable_metadata(cls, v: dict[str, Any]) -> dict[str, Any]:
        return storable_json(v)


class Entity(BaseModel):
    """Represents a named entity (person, organization, concept, etc.)."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    type: str  # 'Person', 'Organization', 'Concept', etc.
    aliases: list[str] = Field(default_factory=list)
    description: str | None = None
    embedding: list[float] | None = None
    salience: float = 0.5
    properties: dict[str, Any] = Field(default_factory=dict)
    first_seen: datetime = Field(default_factory=_utc_now)
    last_accessed: datetime = Field(default_factory=_utc_now)
    access_count: int = 0
    channel: str = "_global"

    @staticmethod
    def compute_embedding_text(name: str, description: str | None, type_: str) -> str:
        """Canonical text used to embed an entity: ``"{name}: {description or type}"``.

        Shared by upsert and update paths so the embedding input stays
        consistent regardless of which code path (re-)embeds the entity.
        """
        return f"{name}: {description or type_}"

    def embedding_text(self) -> str:
        """Canonical embedding text for this entity instance."""
        return self.compute_embedding_text(self.name, self.description, self.type)


class Fact(BaseModel):
    """Represents a factual claim or piece of knowledge."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    claim: str
    claim_hash: str | None = None  # SHA256 hash for indexed duplicate detection
    confidence: float = 0.8
    source: str  # 'extraction', 'user_stated', 'inferred'
    source_turn_id: str | None = None
    entity_ids: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    channel: str = "_global"

    # Access tracking (parity with Entity for reinforcement signal)
    last_accessed: datetime = Field(default_factory=_utc_now)
    access_count: int = 0
    salience: float = 0.5

    # Temporal context (simple: current/past/future)
    temporal_context: str | None = None  # "current", "past", "future", or None

    # Supersession tracking (for corrections and contradictions)
    superseded_at: datetime | None = None
    superseded_by_id: str | None = None
    supersedes_id: str | None = None  # ID of fact this supersedes

    # When the user asked to forget it: out of recall, still on record
    forgotten_at: datetime | None = None

    # Review flags
    flagged_for_review: bool = False

    def model_post_init(self, __context) -> None:
        """Compute claim_hash after initialization if not set."""
        if self.claim_hash is None and self.claim:
            self.claim_hash = compute_claim_hash(self.claim)


class Goal(BaseModel):
    """Represents a user goal or objective."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    description: str
    status: str = "active"  # 'active', 'completed', 'abandoned', 'blocked'
    priority: int = 3  # 1-5
    parent_goal_id: str | None = None
    embedding: list[float] | None = None
    created_at: datetime = Field(default_factory=_utc_now)
    deadline: datetime | None = None
    channel: str = "_global"
    # The conversation that opened the goal (set per-run; None for older/global goals).
    conversation_id: str | None = None


class Strategy(BaseModel):
    """Represents a successful procedural pattern or strategy."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    description: str
    context_pattern: str  # Regex or keywords
    tool_sequence: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None
    success_count: int = 0
    failure_count: int = 0
    last_used: datetime | None = None
    channel: str = "_global"


class Procedure(BaseModel):
    """A distilled, scoped procedural rule — the project/user/domain "how we do it
    here" delta a general model wouldn't already do by default (Slice 1).

    Richer than ``Strategy`` (which keys a tool sequence off a context pattern):
    a ``Procedure`` carries a natural-language trigger + a replayable body and is
    strengthened (not duplicated) as the same pattern recurs.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    trigger: str  # NL condition that activates this — "when presenting a recommendation"
    trigger_features: dict[str, Any] = Field(default_factory=dict)  # situation features (later activation)
    body: str  # the replayable approach / instruction
    rationale: str = ""  # why this is the right behavior
    channel: str = "_global"  # where it applies (_global | user | project | _self_{agent})
    agent_id: str | None = None
    strength: int = 1  # replay/reinforce count
    evidence_refs: list[str] = Field(default_factory=list)  # candidate ids + conversation ids
    signal_kinds: list[str] = Field(default_factory=list)  # e.g. ["correction", "explicit_rule"]
    embedding: list[float] | None = None
    created_at: datetime | None = None
    last_reinforced: datetime | None = None


# "No longer works there" is stored as "works there", with a past time, so a prompt has to give it.
_TOLD_TIME = {"past": "in the past, no longer true; ", "future": "planned, not true yet; "}


class MemoryBundle(BaseModel):
    """Aggregated retrieval result for context injection."""

    relevant_turns: list[dict[str, Any]] = Field(default_factory=list)
    entities: list[dict[str, Any]] = Field(default_factory=list)
    facts: list[dict[str, Any]] = Field(default_factory=list)
    strategies: list[dict[str, Any]] = Field(default_factory=list)
    procedures: list[dict[str, Any]] = Field(default_factory=list)
    active_goals: list[dict[str, Any]] = Field(default_factory=list)
    user_context: dict[str, Any] = Field(default_factory=dict)
    # Conversation leads: lightweight POINTERS to past conversations (never full
    # text) — the agent calls `read_conversation` to load one.
    # Each: {conversation_id, center_turn, title, one_line, timestamp, score}.
    conversation_leads: list[dict[str, Any]] = Field(default_factory=list)

    def to_context_string(
        self,
        *,
        turn_char_limit: int = 2000,
        max_turns: int = 10,
        roles: set | None = None,
        current_conversation_id: str | None = None,
    ) -> str:
        """Format memory bundle as context for LLM prompt.

        Per-turn truncation and turn count are tunable so callers can give
        the model enough verbatim context to actually continue prior work
        (e.g. write a second paragraph that references the first).

        ``roles`` optionally restricts which turn roles are rendered.
        ``current_conversation_id``, when set, drops turns from other
        conversations (cross-conversation history is opt-in via the
        ``recall_user_history`` tool, not auto-injected).
        """
        sections = []

        if self.relevant_turns:
            def _format_turn(t: dict[str, Any]) -> str:
                content = t["content"] or ""
                if len(content) > turn_char_limit:
                    content = content[:turn_char_limit] + "…[truncated]"
                return f"[{t['timestamp']}] {t['role']}: {content}"

            visible = list(self.relevant_turns)
            if roles is not None:
                visible = [t for t in visible if t.get("role") in roles]
            if current_conversation_id is not None:
                visible = [
                    t for t in visible
                    if t.get("conversation_id") == current_conversation_id
                ]
            if visible:
                turns_text = "\n".join(_format_turn(t) for t in visible[:max_turns])
                sections.append(f"## Relevant Past Conversations\n{turns_text}")

        if self.facts:
            facts_text = "\n".join(
                f"- {f['claim']} ({_TOLD_TIME.get(f.get('temporal_context') or '', '')}confidence: {f['confidence']:.0%})"
                for f in self.facts[:10]
            )
            sections.append(f"## Known Facts\n{facts_text}")

        # A bare name tells the agent nothing, and it is what remains of somebody whom the user had forgotten.
        if described := [e for e in self.entities if e.get("description")][:10]:
            entities_text = "\n".join(f"- {e['name']} ({e['type']}): {e['description']}" for e in described)
            sections.append(f"## Relevant Entities\n{entities_text}")

        if self.active_goals:
            goals_text = "\n".join(
                f"- [{g['priority']}] {g['description']} ({g['status']})"
                for g in self.active_goals
            )
            sections.append(f"## Active Goals\n{goals_text}")

        # Key procedures (Slice 1): the always-on "how we work here" procedures — the
        # delta a general model wouldn't already do by default. Maintained, not
        # searched, so it's injected every turn (see ProceduralMemory.get_reflex_procedures).
        if self.procedures:
            def _format_proc(p: dict[str, Any]) -> str:
                trigger = (p.get("trigger") or "").strip()
                body = (p.get("body") or "").strip()
                return f"- {_prefix_trigger(trigger)}: {body}" if trigger else f"- {body}"

            procs_text = "\n".join(_format_proc(p) for p in self.procedures)
            sections.append(
                f"## Learned Procedures (how we work here)\n{procs_text}"
            )

        return "\n\n".join(sections)


def render_conversation_leads(leads: list[dict[str, Any]], *, max_leads: int = 5) -> str:
    """Render conversation leads as POINTERS (never full text).

    Each lead is a hook back to a past conversation; the agent calls ``read_conversation``
    to pull the verbatim turns on demand. Kept deliberately terse so the block
    stays small and the model treats it as a menu, not context to reason over.
    """
    if not leads:
        return ""
    lines = [
        "## Past conversations you can read",
        "Related to this — call `read_conversation` to see what was actually said:",
    ]
    for lead in leads[:max_leads]:
        cid = lead.get("conversation_id")
        center = lead.get("center_turn")
        when = str(lead.get("timestamp") or "")[:10]
        one = (lead.get("one_line") or "").strip()
        title = (lead.get("title") or "a past conversation").strip()
        arg = f", center_turn={center}" if center is not None else ""
        lines.append(f"- [{when}] {title}: {one} — `read_conversation(conversation_id='{cid}'{arg})`")
    return "\n".join(lines)
