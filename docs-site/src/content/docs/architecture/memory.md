# Memory System Architecture

Technical architecture documentation for AgentX's cognitive memory system.

## Design Principles

- **Extensibility**: Easy to add new memory types, stores, or extraction methods without backwards-compatibility constraints
- **Transparency**: All memory operations traceable per session/conversation based on logging settings
- **Auditability**: Full query trace and operation audit trail in PostgreSQL
- **Channel Scoping**: Memory organized into channels — `_global` (default, user-wide) and project channels

## System Architecture

Memory is stored in **PostgreSQL** with the pgvector extension; working memory is in **Redis**. The
class for each kind of lasting memory is in `memory/<name>.py`, and `WorkingMemory` is in
`memory/working.py`. The memory system is organized into four layers:

### 1. Interface Layer
- **AgentMemory** - Main unified API
- Provides high-level operations for storing and retrieving memories
- Manages coordination between different memory types
- Accepts `channel` parameter (default `"_global"`) for memory scoping
- Goal lifecycle management (add, get, complete)

### 2. Memory Subsystems

#### Episodic Memory (`memory/episodic.py`)
Stores conversation history with full context:

```python
class EpisodicMemory:
    def store_turns(turns, user_id, channel="_global", agent_id=None) -> List[Turn]
    def store_turn(turn, user_id, channel="_global", agent_id=None) -> None
    def vector_search(query_embedding, top_k, user_id, time_window_hours, channel) -> List[Dict]
    def get_conversation(conversation_id, user_id, channel) -> List[Turn]
    def get_recent_turns(user_id, hours, limit, channel) -> List[Dict]
```

**Storage:**
- `conversation_logs`: the transcript, the lasting record of every turn
- `memory_conversations` and `memory_turns`: memory's own copy of the conversation, which recall
  searches and consolidation reads

A turn is stored when its transcript row commits. Its memory row is written in the same transaction,
best effort: if it cannot be written, the transcript row stands.

**Indexing:**
- HNSW index on turn embeddings (cosine distance)
- One position per turn: `(user_id, conversation_id, turn_index)` is unique
- `(user_id, timestamp)` for recent turns, and small partial indexes that hold only the turns still
  to consolidate

#### Semantic Memory (`memory/semantic.py`)
Manages entities, facts, and conceptual knowledge:

```python
class SemanticMemory:
    def upsert_entity(entity, user_id, channel="_global") -> Entity
    def store_fact(fact, user_id, channel="_global") -> None
    def supersede_fact(original_fact_id, new_fact, user_id, channel, reason) -> Optional[Fact]
    def forget_fact(fact_id, user_id, channel) -> Optional[Dict]
    def vector_search_facts(query_embedding, top_k, min_confidence, user_id, channel) -> List[Dict]
    def vector_search_entities(query_embedding, top_k, user_id, channel) -> List[Dict]
    def keyword_search_facts(keywords, user_id, channels, limit) -> List[Dict]
    def get_entity_graph(entity_ids, depth, user_id, channel, max_related) -> Dict
    def create_relationship(source_id, target_id, rel_type, properties, user_id, channel) -> None
```

**Storage:**
- `memory_entities` and `memory_facts`, each row with its channel and its vector
- `memory_edges`: how they are related, one row per relationship

**Search:**
- By meaning: cosine distance over the vectors (see [Vector Search](#vector-search))
- By keyword: BM25 over the claims of the user's own facts, so a word weighs by how rare it is among
  them
- By relationship: `get_entity_graph` follows relationships between entities, up to three steps, and
  returns each related entity once, by its shortest path

Salience says how much a fact matters. It starts at 0.5, and a fact that the user wants remembered is
marked with 0.9. The key facts, those at 0.6 and more, are part of every chat's prompt.

A forgotten fact stays on record with the time it was forgotten, and a superseded one with the time
the newer one was said. Recall does not return them, and the fact listing still shows them.

#### Procedural Memory (`memory/procedural.py`)
Tracks tool usage and successful strategies:

```python
class ProceduralMemory:
    def record_invocation(conversation_id, turn_id, tool_name, tool_input, tool_output,
                          success, latency_ms, channel, turn_index, user_id) -> None
    def learn_procedure(trigger, body, rationale, channel, agent_id, ..., user_id) -> Procedure
    def find_procedures(query, channels, top_k, min_score, user_id) -> List[Procedure]
    def get_reflex_procedures(channels, limit, user_id) -> List[Dict]
    def learn_strategy(description, context_pattern, tool_sequence,
                       from_conversation_id, success, user_id, channel) -> Strategy
    def find_strategies(task_description, top_k, user_id, channel) -> List[Strategy]
    def reinforce_strategy(strategy_id, success, user_id, channel) -> bool
```

**Storage:**
- `memory_strategies` and `memory_procedures`, each row with its channel and its vector
- `memory_tool_invocations`: every tool call, with its input, output, outcome and latency

**Learning Mechanism:**
- Tracks success/failure counts for strategies
- Calculates success rates for recommendation
- Links strategies and procedures to the conversations they came from

#### Working Memory (`memory/working.py`)
Fast, ephemeral storage for current session:

```python
class WorkingMemory:
    # Key pattern: working:{user_id}:{channel}:{conversation_id}:*
    def add_turn(turn) -> None
    def get_recent_turns(limit) -> List[Dict]
    def set(key, value, ttl_seconds) -> None
    def get(key) -> Optional[Any]
    def delete(key) -> None
    def get_context() -> Dict
    def clear_session() -> None
```

**Storage:**
- A Redis list for turns (keys include channel segment)
- Redis strings (with TTL) for context values
- Automatic expiration after 1 hour (configurable)

**Key Patterns:**
- `working:{user_id}:{channel}:{conversation_id}:turns` - Recent turns
- `working:{user_id}:{channel}:{conversation_id}:context` - Context window
- `consolidation:job:{job_id}` - Consolidation job tracking
- `consolidation:lock:{conversation_id}` - Consolidation locks
- `session:{session_id}:*` - Session-scoped ephemeral data

### 3. Retrieval Layer

Multi-strategy retrieval engine combines:

```python
class MemoryRetriever:
    def retrieve(query, user_id, channels, top_k, include_episodic,
                include_semantic, include_procedural,
                time_window_hours) -> MemoryBundle
```

**Channel Behavior:**
- Retrieval always queries both the active channel AND `_global`
- Results are merged and deduplicated
- Cross-channel matches are logged in the audit trail

**Base Strategies:**
1. **Vector Similarity**: Embed query and search each memory type
2. **Relationships**: Expand from matched entities to the entities related to them
3. **Temporal Filtering**: Boost recent memories, filter by time window
4. **Reranking**: Ensure diversity, limit items per conversation

**Retrieval Weights:**
- Episodic: 0.3
- Semantic (Facts): 0.25
- Semantic (Entities): 0.2
- Procedural: 0.15
- Recency: 0.1

#### RecallLayer (`memory/recall.py`)

Enhanced retrieval layer that wraps the base `MemoryRetriever` with additional techniques:

| Technique | Description | When Useful |
|-----------|-------------|-------------|
| Hybrid search | BM25 + vector with RRF fusion | Keyword-heavy queries |
| Entity-centric | Facts about the entities that match the query | "Tell me about X" queries |
| Query expansion | Rewrites questions as statements | Improves vector match quality |
| HyDE | Generates hypothetical answer, searches for similar real content | Abstract or vague queries |
| Self-query | LLM extracts structured filters from natural language | "What did I say last week about..." |

Each technique is independently configurable via recall settings. `RecallMetrics` tracks per-technique latency and result counts.

#### Extraction Pipeline (`extraction/service.py`)

LLM-based extraction of entities, facts, and relationships from conversation text:

- **Combined extraction** — Single LLM call extracts entities + facts + relationships (~75% fewer API calls vs. separate extraction)
- **Confidence calibration** — Maps LLM certainty labels to numeric scores: explicit=0.95, implied=0.85, inferred=0.70, uncertain=0.50
- **Temporal context** — Extracts temporal tags (`current`, `past`, `future`) per fact
- **Subject attribution** — Each fact carries a `subject` (`user` / `agent` / `third_party`). Both user and assistant turns are extracted, and consolidation routes a fact by its subject — agent facts to `_self_{agent_id}`, user/third-party facts to the active channel — rather than by which turn it came from. This keeps the user's memory and the agent's self-knowledge from bleeding into each other.
- **Bulletproof entity linking** — A fact's mentioned entity names resolve to `ABOUT` edges from the fact to each entity via batch map → name/alias/slug lookup → auto-created stub entity, so facts are never silently orphaned from their entities (`fact_entity_links_recovered` / `fact_entity_stubs_created` metrics track recoveries/stubs).
- **Contradiction detection** — One LLM call compares a new fact with the stored facts close to it. A repetition in nearly the same words is left out; a contradiction is resolved via prefer_new, prefer_old, or flag_review; anything else is stored next to them
- **Time** — A claim is as old as its message, and a fact as new as the last one that says it. A replaced or forgotten fact keeps out only what was said before that, and a claim never replaces a fact that was said later
- **User correction handling** — Detects correction patterns ("actually...", "no, I meant..."); supersedes old facts, with a `SUPERSEDES` edge from the new fact to the old one
- **Models** — Each step can have a model of its own (`combined_extraction_model` reads the messages). One without follows its [model role](../getting-started/settings-reference.md), then `feature_default_model`, then the default chat model
- **Off switch** — With `extraction_enabled` off, the jobs that learn from chats do nothing. Messages stay unread and are learned from when it is on again

#### Reinforcement Signals

Facts and entities gain reinforcement through usage:
- `access_count` increments on each retrieval
- `last_accessed` updates on each retrieval
- `salience` is used as a boost factor in reranking (temporal boost: current=1.2x, past=0.7x)

### 4. Background Processing

Consolidation worker runs scheduled jobs:

```python
class ConsolidationWorker:
    jobs = {
        "consolidate": {"func": consolidate_episodic_to_semantic, "interval_minutes": 15},
        "patterns": {"func": detect_patterns, "interval_minutes": 60},
        "promote": {"func": promote_to_global, "interval_minutes": 60},
        "decay": {"func": apply_memory_decay, "interval_minutes": 1440},
        "cleanup": {"func": cleanup_old_memories, "interval_minutes": 1440},
        "audit_partitions": {"func": manage_audit_partitions, "interval_minutes": 1440},
        "entity_linking": {"func": link_facts_to_entities, "interval_minutes": 30},
        "distill_procedures": {"func": distill_procedures, "interval_minutes": 30},
    }
```

**Jobs:**
- **consolidate_episodic_to_semantic**: Extracts entities and facts from conversations
- **detect_patterns**: Learns strategies from successful conversations
- **apply_memory_decay**: Reduces salience/confidence over time
- **cleanup_old_memories**: Archives old conversations, deletes low-salience entities
- **promote_to_global**: Promotes prominent entities and facts from project channels to `_global`
- **manage_audit_partitions**: Creates future partitions, drops old ones per retention policy
- **link_facts_to_entities**: Connects facts that have no entity yet to the ones they name, except in a channel that is being extracted. Also gives messages and entities that were stored without a vector theirs. Asks no language model
- **distill_procedures**: Distills staged corrections and rules into procedures

### 5. Audit Layer

All memory operations are logged to PostgreSQL for traceability:

```python
class MemoryAuditLogger:
    def log_write(operation, memory_type, channel, affected_ids, metadata) -> None
    def log_read(query, channels_searched, result_count, latency_ms) -> None
    def log_promotion(fact_id, source_channel, reason, thresholds) -> None
```

**Log Levels:**
- `off`: No audit logging
- `writes`: Only log mutations (default)
- `reads`: Log reads and writes
- `verbose`: Full query traces with payloads

**Promotion Thresholds (configurable):**
- `confidence >= 0.85`
- `access_count >= 5`
- `conversations >= 2`

Active thresholds are snapshotted in each audit log entry for reproducibility.

## Memory Channels

Channels organize memory into traceable scopes:

| Channel | Description |
|---------|-------------|
| `_global` | Default channel, user-wide memory (preferences, general facts) |
| `<project>` | Project-specific memory containers (e.g., `my-rust-project`) |

**Key behaviors:**
- Channels are **traceable scopes, not isolation boundaries**. The boundary is the user: every memory
  row belongs to one, and the database keeps users apart (see [Row-Level Security](#row-level-security))
- Retrieval queries both active channel + `_global`, merging results
- Cross-channel intersections are logged in audit trail
- Prominent project facts auto-promote to `_global` based on thresholds

## Database Schemas

The schema is managed by Alembic (`alembic/`): a frozen baseline and one revision per change. Vector
columns are created at the width the deployment's embedder uses (`EMBEDDING_DIMENSIONS`, 1024 by
default).

### Memory Tables

These tables hold memory. Every row has an owner: `user_id` is never empty, and it leads the primary
key of every table but `memory_tool_invocations`, whose rows are numbered. Foreign keys carry it, so
a reference cannot leave its user. `embedder` names the model that made a row's vector. The columns
below are the main ones.

#### memory_conversations
```sql
CREATE TABLE memory_conversations (
    user_id             TEXT        NOT NULL,
    id                  TEXT        NOT NULL,
    channel             TEXT        NOT NULL DEFAULT '_global',
    agent_id            TEXT,
    started_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    consolidated        TIMESTAMPTZ,            -- last sweep of its user turns
    self_consolidated   TIMESTAMPTZ,            -- last sweep of its assistant turns
    archived            BOOLEAN     NOT NULL DEFAULT FALSE,
    patterns_extracted  BOOLEAN     NOT NULL DEFAULT FALSE,
    outcome_success     BOOLEAN,                -- NULL: no outcome recorded
    outcome_task_type   TEXT,
    PRIMARY KEY (user_id, id)
);
```

#### memory_turns
```sql
CREATE TABLE memory_turns (
    user_id             TEXT        NOT NULL,
    id                  TEXT        NOT NULL,
    conversation_id     TEXT        NOT NULL,   -- → memory_conversations, deleted with it
    turn_index          INTEGER     NOT NULL,   -- the transcript's position
    timestamp           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    role                TEXT        NOT NULL,
    content             TEXT        NOT NULL,
    token_count         INTEGER,
    channel             TEXT        NOT NULL DEFAULT '_global',
    agent_id            TEXT,
    agent_name          TEXT,
    consolidated_at     TIMESTAMPTZ,            -- when consolidation read it
    archived            BOOLEAN     NOT NULL DEFAULT FALSE,
    embedding           vector(1024),
    embedder            TEXT,
    PRIMARY KEY (user_id, id),
    UNIQUE (user_id, conversation_id, turn_index)
);
```

#### memory_entities
```sql
CREATE TABLE memory_entities (
    user_id             TEXT        NOT NULL,
    id                  TEXT        NOT NULL,
    name                TEXT        NOT NULL,
    type                TEXT        NOT NULL,
    aliases             TEXT[]      NOT NULL DEFAULT '{}',
    description         TEXT,
    salience            DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    properties          JSONB       NOT NULL DEFAULT '{}',
    channel             TEXT        NOT NULL DEFAULT '_global',
    first_seen          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_accessed       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    access_count        INTEGER     NOT NULL DEFAULT 0,
    promoted_from       TEXT[]      NOT NULL DEFAULT '{}',  -- channels it was promoted from
    embedding           vector(1024),
    embedder            TEXT,
    PRIMARY KEY (user_id, id)
);
```

#### memory_facts
```sql
CREATE TABLE memory_facts (
    user_id             TEXT        NOT NULL,
    id                  TEXT        NOT NULL,
    claim               TEXT        NOT NULL,
    claim_hash          TEXT,                   -- for the duplicate check
    confidence          DOUBLE PRECISION NOT NULL DEFAULT 0.8,
    source              TEXT        NOT NULL,
    source_turn_id      TEXT,                   -- the turn it came from
    channel             TEXT        NOT NULL DEFAULT '_global',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_accessed       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    access_count        INTEGER     NOT NULL DEFAULT 0,
    salience            DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    temporal_context    TEXT,                   -- current | past | future
    superseded_at       TIMESTAMPTZ,
    superseded_by_id    TEXT,
    supersedes_id       TEXT,
    forgotten_at        TIMESTAMPTZ,
    flagged_for_review  BOOLEAN     NOT NULL DEFAULT FALSE,
    promoted_from       TEXT[]      NOT NULL DEFAULT '{}',
    embedding           vector(1024),
    embedder            TEXT,
    claim_tsv           tsvector GENERATED ALWAYS AS (to_tsvector('simple', claim)) STORED,
    PRIMARY KEY (user_id, id)
);
```

#### memory_goals
```sql
CREATE TABLE memory_goals (
    user_id             TEXT        NOT NULL,
    id                  TEXT        NOT NULL,
    description         TEXT        NOT NULL,
    status              TEXT        NOT NULL DEFAULT 'active',  -- active | completed | abandoned | blocked
    priority            INTEGER     NOT NULL DEFAULT 3,
    parent_goal_id      TEXT,                   -- → memory_goals; cleared when the parent goes
    channel             TEXT        NOT NULL DEFAULT '_global',
    conversation_id     TEXT,                   -- the conversation that opened it
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deadline            TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,            -- set by complete_goal()
    result              TEXT,                   -- completion result/summary
    embedding           vector(1024),
    embedder            TEXT,
    PRIMARY KEY (user_id, id)
);
```

**Goal Lifecycle:**
- `add_goal(goal)` → Stores the goal, under its parent if it has one
- `get_goal(goal_id)` → Retrieves Goal by ID with parent info
- `complete_goal(goal_id, status, result)` → Updates status, sets completed_at and result; a goal that is already closed can be closed again
- `TaskPlanner` creates a goal for a plan, and one sub-goal per step of a multi-step plan, when memory is provided
- The plan executor closes each step's goal when the step ends: `completed`, `blocked` (the step failed) or `abandoned` (the step was skipped or the plan cancelled)
- The plan executor closes the plan's goal when the plan ends: `completed` when at least one step completed, `blocked` when none did, `abandoned` when the plan is cancelled, or stopped while steps are still to run
- A plan stopped before its steps are done also has the goals of its unfinished steps closed as `abandoned`; a chat message that continues it makes a new plan, with goals of its own

#### memory_strategies and memory_procedures
```sql
CREATE TABLE memory_strategies (
    user_id             TEXT        NOT NULL,
    id                  TEXT        NOT NULL,
    description         TEXT        NOT NULL,
    context_pattern     TEXT        NOT NULL,
    tool_sequence       TEXT[]      NOT NULL DEFAULT '{}',
    success_count       INTEGER     NOT NULL DEFAULT 0,
    failure_count       INTEGER     NOT NULL DEFAULT 0,
    channel             TEXT        NOT NULL DEFAULT '_global',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_used           TIMESTAMPTZ,
    embedding           vector(1024),
    embedder            TEXT,
    PRIMARY KEY (user_id, id)
);

CREATE TABLE memory_procedures (
    user_id             TEXT        NOT NULL,
    id                  TEXT        NOT NULL,
    trigger             TEXT        NOT NULL,   -- the situation it applies to
    trigger_features    JSONB       NOT NULL DEFAULT '{}',
    body                TEXT        NOT NULL,   -- what to do then
    rationale           TEXT        NOT NULL DEFAULT '',
    channel             TEXT        NOT NULL DEFAULT '_global',
    agent_id            TEXT,
    strength            INTEGER     NOT NULL DEFAULT 1,  -- grows each time it is reinforced
    evidence_refs       TEXT[]      NOT NULL DEFAULT '{}',
    signal_kinds        TEXT[]      NOT NULL DEFAULT '{}',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_reinforced     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    embedding           vector(1024),
    embedder            TEXT,
    PRIMARY KEY (user_id, id)
);
```

#### memory_tool_invocations
```sql
CREATE TABLE memory_tool_invocations (
    id                  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id             TEXT        NOT NULL,
    conversation_id     TEXT        NOT NULL,   -- → memory_conversations, deleted with it
    turn_index          INTEGER,
    timestamp           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    tool_name           TEXT        NOT NULL,
    tool_input          JSONB,
    tool_output         JSONB,
    success             BOOLEAN,
    latency_ms          INTEGER,
    error_message       TEXT,
    channel             TEXT        NOT NULL DEFAULT '_global'
);
```

#### memory_edges
```sql
CREATE TABLE memory_edges (
    user_id             TEXT        NOT NULL,
    src_type            TEXT        NOT NULL,   -- conversation | entity | fact | strategy | procedure
    src_id              TEXT        NOT NULL,
    rel                 TEXT        NOT NULL,   -- the kind of relationship
    predicate           TEXT        NOT NULL DEFAULT '',  -- what it says: "works for", "part of"
    dst_type            TEXT        NOT NULL,
    dst_id              TEXT        NOT NULL,
    channel             TEXT,
    confidence          DOUBLE PRECISION,
    props               JSONB       NOT NULL DEFAULT '{}',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, src_type, src_id, rel, predicate, dst_type, dst_id)
);
```

| `rel` | From → to | Meaning |
|-------|-----------|---------|
| `ABOUT` | fact → entity | What the fact is about |
| `RELATES_TO` | entity → entity | How two entities are related; the meaning is in `predicate` |
| `MENTIONS` | conversation → entity | The entity came up in the conversation |
| `DERIVED_FROM` | fact → conversation | Where the fact was learned |
| `SUPERSEDES` | fact → fact | The correction, and the fact it replaced |
| `SUCCEEDED_IN`, `FAILED_IN` | strategy → conversation | Where the strategy was used, and how it went |
| `DISTILLED_FROM` | procedure → conversation | Where the procedure was learned |

Deleting a record deletes the edges that touch it. Ownership, a goal's parent and a turn's
conversation are columns, not edges.

#### Indexes

- **Vectors**: HNSW on cosine distance for turns, entities, facts, strategies and procedures
- **Scope**: `(user_id, channel)` on conversations, entities, facts, strategies and procedures
- **Lookups**: the user's facts by claim hash, entities by name, goals by status, conversation and
  parent, tool calls by conversation and by tool, edges by either end
- **Text**: GIN on the word list of each claim (`claim_tsv`)

#### Row-Level Security

Every memory table forces row-level security. A transaction names one user and then sees and writes
that user's rows only; a transaction that names nobody sees nothing. Work that spans users, such as
finding the conversations to consolidate, runs under a separate database role. Both roles are entered
in one module (`memory/scope.py`), and neither can log in. See
[Database Stack](./databases.md#postgresql-1) for what a PostgreSQL of your own has to allow.

### Other Tables

#### conversation_logs

The transcript. History, restore and conversation search read it. It holds no vectors: a turn's vector
lives once, in `memory_turns`.

```sql
CREATE TABLE conversation_logs (
    id BIGSERIAL PRIMARY KEY,
    conversation_id UUID NOT NULL,
    turn_index INTEGER NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    role VARCHAR(20) NOT NULL,
    content TEXT NOT NULL,
    content_hash VARCHAR(64),
    token_count INTEGER,
    model VARCHAR(100),
    channel VARCHAR(100) NOT NULL DEFAULT '_global',
    agent_id VARCHAR(100),
    metadata JSONB DEFAULT '{}',
    user_id TEXT,
    turn_id TEXT,                        -- the turn's id in memory_turns
    UNIQUE(conversation_id, turn_index)
);

CREATE INDEX idx_logs_timestamp ON conversation_logs USING BRIN (timestamp);
CREATE INDEX idx_logs_conversation ON conversation_logs (conversation_id);
CREATE INDEX idx_logs_channel ON conversation_logs (channel);
CREATE INDEX idx_logs_agent ON conversation_logs (agent_id);
CREATE UNIQUE INDEX idx_logs_user_turn ON conversation_logs (user_id, turn_id) WHERE turn_id IS NOT NULL;
CREATE INDEX idx_conversation_logs_content_fts ON conversation_logs USING GIN (to_tsvector('simple', content));
```

#### user_profiles
```sql
CREATE TABLE user_profiles (
    user_id VARCHAR(100) PRIMARY KEY,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    preferences JSONB DEFAULT '{}',
    expertise_areas JSONB DEFAULT '[]',
    communication_style JSONB DEFAULT '{}',
    metadata JSONB DEFAULT '{}'
);
```

#### memory_audit_log (Partitioned)
```sql
CREATE TABLE memory_audit_log (
    id BIGSERIAL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    operation VARCHAR(50) NOT NULL,      -- 'store', 'retrieve', 'update', 'delete', 'promote'
    memory_type VARCHAR(50) NOT NULL,    -- 'episodic', 'semantic', 'procedural', 'working'
    user_id VARCHAR(100),
    session_id VARCHAR(100),
    conversation_id UUID,
    source_channel VARCHAR(100),         -- Channel where operation originated
    target_channels TEXT[],              -- Channels queried/affected
    query_text TEXT,                     -- For retrieval: the query used
    result_count INTEGER,
    latency_ms INTEGER,
    success BOOLEAN DEFAULT TRUE,
    error_message TEXT,
    -- Promotion tracking
    promoted_from_channel VARCHAR(100),
    promotion_confidence FLOAT,
    promotion_access_count INTEGER,
    promotion_conversation_count INTEGER,
    -- Configuration snapshot
    config_snapshot JSONB DEFAULT '{}',
    metadata JSONB DEFAULT '{}',
    PRIMARY KEY (id, timestamp)
) PARTITION BY RANGE (timestamp);

-- Daily partitions created automatically
-- Retention managed by drop_old_audit_partitions(retention_days)

CREATE INDEX idx_audit_user ON memory_audit_log (user_id, timestamp);
CREATE INDEX idx_audit_session ON memory_audit_log (session_id, timestamp);
CREATE INDEX idx_audit_operation ON memory_audit_log (operation, timestamp);
CREATE INDEX idx_audit_memory_type ON memory_audit_log (memory_type, timestamp);
CREATE INDEX idx_audit_source_channel ON memory_audit_log (source_channel, timestamp);
```

#### schema_version
```sql
CREATE TABLE schema_version (
    version INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```
> **Note:** `schema_version` is **vestigial**. The schema's version is Alembic's own
> `alembic_version` table; the baseline is `alembic/baseline.sql`. See Decisions.md ADR-9.

## Data Flow

### 1. Storing a Conversation Turn

```
User Input → AgentMemory.store_turns()
    ├─→ Generate embeddings (best effort; a turn without one gets it later)
    ├─→ EpisodicMemory.store_turns() → PostgreSQL, one transaction
    │   ├─→ conversation_logs (the transcript row: the turn is stored when it commits)
    │   └─→ memory_conversations + memory_turns (best effort)
    └─→ WorkingMemory.add_turn() → Redis (session cache)
```

### 2. Memory Retrieval

```
Query → AgentMemory.recall()
    └─→ MemoryRetriever.retrieve()
        ├─→ Generate query embedding
        ├─→ EpisodicMemory.vector_search() → relevant turns
        ├─→ SemanticMemory.vector_search_facts() → relevant facts
        ├─→ SemanticMemory.vector_search_entities() → relevant entities
        │   └─→ SemanticMemory.get_entity_graph() → expand to related
        ├─→ ProceduralMemory.find_strategies() → applicable strategies
        ├─→ Get active goals and user context
        └─→ Rerank and return MemoryBundle
```

### 3. Background Consolidation

```
ConsolidationWorker (every 15 min)
    └─→ consolidate_episodic_to_semantic()
        ├─→ Query unconsolidated conversations (with user_id, channel)
        ├─→ Create AgentMemory instance per user/channel
        ├─→ Extract entities → ConsolidationStore.store_entities() (with embeddings)
        ├─→ Extract facts → AgentMemory.learn_fact() (with embeddings)
        └─→ Mark conversation as consolidated
```

The consolidation job reaches the database only through the memory classes, which keeps embedding
generation and the data model consistent.

## Memory Decay

Implements forgetting curve based on:

- **Time since last access**: Exponential decay
- **Access frequency**: Logarithmic boost
- **Recency**: Inverse exponential boost

```python
# Exponential decay formula
decayed_value = initial_value * (decay_rate ** days_since_access)

# Default decay rate: 0.95 (5% daily decay)
# Half-life ≈ 14 days
```

**Decay Targets:**
- Entity salience: Daily decay for entities not accessed in 24h
- Fact confidence: Daily decay for inferred facts more than a week old (slower decay)

## Performance Considerations

### Vector Search

- A search ranks the rows of one user, within the channels asked for
- When 2,000 rows or fewer qualify they are ranked exactly, without the index
- Above that the HNSW index is asked, and it keeps scanning until enough of the user's rows are found;
  if it still comes back short, the rows are ranked exactly
- A result shorter than `top_k` therefore means there was nothing more to find

### Relationship Limits

- An expansion goes at most three steps out from each starting entity (recall asks for two)
- Each starting entity brings a bounded number of its nearest related entities (50 by default, 100 at
  most)

### Redis Memory Management

- Use TTLs on all working memory keys
- Configure LRU eviction policy: `maxmemory-policy allkeys-lru`
- Monitor memory usage with `INFO memory`

### PostgreSQL

- BRIN indexes for timestamp columns (highly efficient for time-series)
- `memory_audit_log` is partitioned by day
- `memory_entities` and `memory_facts` leave a fifth of each page free, so recording that a row was
  recalled usually does not touch the vector index
- Use `EXPLAIN ANALYZE` to optimize slow queries

## Scaling Considerations

### Horizontal Scaling

- **PostgreSQL**: Use read replicas for analytics queries
- **Redis**: Use Redis Cluster for distributed caching

### Vertical Scaling

- **PostgreSQL**: Tune `shared_buffers`, `work_mem`, `effective_cache_size`
- **Redis**: Allocate 512MB-2GB depending on working memory size

### Data Retention

- Archive conversations older than 90 days (configurable)
- Delete entities with salience < 0.1 not accessed in 30 days that no fact is about
- Keep audit logs in PostgreSQL for compliance (longer retention)

## Security Considerations

- Store embeddings in vector format (not reversible to text)
- Encrypt sensitive data in PostgreSQL
- Use connection pooling to prevent exhaustion
- Implement rate limiting on retrieval operations
- Bind every value as a query parameter
- Keep users apart with [row-level security](#row-level-security)

## Monitoring

Key metrics to track:

- **Memory size**: Size of the `memory_*` tables (`memory_size_mb` in the storage figures)
- **Query performance**: P50, P95, P99 latencies for retrieval
- **Consolidation lag**: Time between conversation end and consolidation
- **Cache hit rate**: Redis cache effectiveness
- **Decay rate**: Number of entities/facts decayed per day
