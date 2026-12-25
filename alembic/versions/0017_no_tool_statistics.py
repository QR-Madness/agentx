"""the per-tool statistics go

`memory_tools` counted a user's calls of each tool, a running total beside the calls
themselves. Every recorded call wrote to it, and only tests read the counts. The calls
stay, one row each in `memory_tool_invocations`.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0017_no_tool_statistics"
down_revision: str | Sequence[str] | None = "0016_transcript_without_vectors"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# As 0009 made the table, and as 0010 set who may see its rows.
_MEMORY_TOOLS = """
CREATE TABLE memory_tools (
    user_id             TEXT        NOT NULL CHECK (user_id <> ''),
    name                TEXT        NOT NULL,
    usage_count         INTEGER     NOT NULL DEFAULT 0,
    success_count       INTEGER     NOT NULL DEFAULT 0,
    avg_latency_ms      DOUBLE PRECISION,
    PRIMARY KEY (user_id, name)
)
"""
_WHO_SEES_IT = (
    "ALTER TABLE memory_tools ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE memory_tools FORCE ROW LEVEL SECURITY",
    """
    CREATE POLICY memory_tenant ON memory_tools
        USING      (user_id = (SELECT NULLIF(current_setting('agentx.user_id', true), '')))
        WITH CHECK (user_id = (SELECT NULLIF(current_setting('agentx.user_id', true), '')))
    """,
    """
    CREATE POLICY memory_system ON memory_tools TO agentx_memory_system
        USING      ((SELECT current_user) = 'agentx_memory_system')
        WITH CHECK ((SELECT current_user) = 'agentx_memory_system')
    """,
    "GRANT SELECT, INSERT, UPDATE, DELETE ON memory_tools TO agentx_memory, agentx_memory_system",
)


def upgrade() -> None:
    op.execute("DROP TABLE IF EXISTS memory_tools")


def downgrade() -> None:
    """The table comes back empty: the counts are gone."""
    op.execute(_MEMORY_TOOLS)
    for statement in _WHO_SEES_IT:
        op.execute(statement)
