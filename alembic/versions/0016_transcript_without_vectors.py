"""the transcript keeps no vectors, and two tables that nothing uses go (ADR-21, ADR-22)

PostgreSQL is the one memory store, and a turn's vector and a tool call each have
one place in it. This revision drops what stands beside those places:

- **`conversation_logs.embedding`** and its index `idx_logs_embedding`. The
  transcript is the record of what was said. A turn's vector is derived from it
  and lives on the turn's projection (`memory_turns.embedding`), which is what
  recall searches.
- **`tool_invocations`** and its indexes. A tool call is one row of
  `memory_tool_invocations`, with its input, output and error.
- **`memory_timeline`** and its indexes. Nothing writes it or reads it.

No row of the transcript and no row of a `memory_*` table of 0009 is touched.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0016_transcript_without_vectors"
down_revision: str | Sequence[str] | None = "0015_conversation_log_identity"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# As baseline.sql has them.
_MEMORY_TIMELINE = """
CREATE TABLE memory_timeline (
    id BIGSERIAL PRIMARY KEY,
    memory_type VARCHAR(50) NOT NULL,
    neo4j_node_id VARCHAR(100),
    event_time TIMESTAMPTZ NOT NULL,
    summary TEXT,
    embedding vector(1024),
    importance_score FLOAT DEFAULT 0.5,
    access_count INTEGER DEFAULT 0,
    last_accessed TIMESTAMPTZ,
    archived BOOLEAN DEFAULT FALSE,
    channel VARCHAR(100) NOT NULL DEFAULT '_global',
    metadata JSONB DEFAULT '{}'
)
"""
_TOOL_INVOCATIONS = """
CREATE TABLE tool_invocations (
    id BIGSERIAL PRIMARY KEY,
    conversation_id UUID NOT NULL,
    turn_index INTEGER NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    tool_name VARCHAR(100) NOT NULL,
    tool_input JSONB NOT NULL,
    tool_output JSONB,
    success BOOLEAN,
    latency_ms INTEGER,
    error_message TEXT,
    channel VARCHAR(100) NOT NULL DEFAULT '_global'
)
"""


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_logs_embedding")
    op.execute("ALTER TABLE conversation_logs DROP COLUMN IF EXISTS embedding")
    op.execute("DROP TABLE IF EXISTS tool_invocations")
    op.execute("DROP TABLE IF EXISTS memory_timeline")


def downgrade() -> None:
    """The column and the two tables come back empty, as the baseline made them: the
    values are gone. The vector columns are `vector(1024)`, the baseline's size,
    whatever size the embedder is configured for."""
    op.execute("ALTER TABLE conversation_logs ADD COLUMN embedding vector(1024)")
    op.execute(
        "CREATE INDEX idx_logs_embedding ON conversation_logs "
        "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )

    op.execute(_MEMORY_TIMELINE)
    op.execute("CREATE INDEX idx_timeline_time ON memory_timeline USING BRIN (event_time)")
    op.execute("CREATE INDEX idx_timeline_type ON memory_timeline (memory_type)")
    op.execute("CREATE INDEX idx_timeline_importance ON memory_timeline (importance_score DESC)")
    op.execute("CREATE INDEX idx_timeline_channel ON memory_timeline (channel)")
    op.execute(
        "CREATE INDEX idx_timeline_embedding ON memory_timeline "
        "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )

    op.execute(_TOOL_INVOCATIONS)
    op.execute("CREATE INDEX idx_tools_conversation ON tool_invocations (conversation_id)")
    op.execute("CREATE INDEX idx_tools_name ON tool_invocations (tool_name)")
    op.execute("CREATE INDEX idx_tools_timestamp ON tool_invocations USING BRIN (timestamp)")
    op.execute("CREATE INDEX idx_tools_channel ON tool_invocations (channel)")
