# Database Stack

AgentX runs on two databases. **PostgreSQL** with the pgvector extension holds everything that lasts:
memory, conversation transcripts, documents and the audit log. **Redis** holds what is short-lived:
working memory, sessions and caches.

## Overview

```mermaid
graph TB
    API[Django API]
    Postgres[PostgreSQL<br/>+ pgvector]
    Redis[Redis<br/>Cache]

    API -->|Memory, transcripts, documents| Postgres
    API -->|Working memory, sessions, cache| Redis

    style Postgres fill:#336791
    style Redis fill:#DC382D
```

## Database Roles

### PostgreSQL + pgvector

**Purpose**: The one store for memory and for every other lasting record

**What it holds**:

| Tables | Contents |
|--------|----------|
| `memory_conversations`, `memory_turns` | Conversations and turns as memory sees them, each turn with its vector |
| `memory_entities`, `memory_facts`, `memory_edges` | What memory knows, and how it is related |
| `memory_goals`, `memory_strategies`, `memory_procedures` | Goals, learned strategies and distilled procedures |
| `memory_tools`, `memory_tool_invocations` | Tool calls, and each user's running statistics per tool |
| `procedure_candidates` | Corrections and rules waiting to be distilled into procedures |
| `conversation_logs` | The transcript: every turn of every conversation |
| `conversation_state`, `conversation_meta` | A conversation's working state, title and archive flag |
| `workspaces`, `documents`, `document_chunks` | Projects, their files, and the passages searched in them |
| `memory_audit_log` | Memory operations, partitioned by day |
| `usage_events`, `agentx_auth` | The usage ledger and accounts |

The memory tables are described column by column in
[Memory System Architecture](./memory.md#database-schemas).

**Configuration**:

- Port: 5432
- Database: `agent_memory`
- User: `agent`
- Data: `./data/postgres`
- Extensions: `vector` (pgvector), `pg_trgm`

**Vector search**: memory rows carry their embedding in a `vector` column with an HNSW index on
cosine distance. A search ranks the rows of one user; when few rows qualify they are ranked exactly,
without the index.

```sql
-- The five facts of a user nearest a query vector
SELECT claim, embedding <=> '[0.1, 0.2, ...]' AS distance
FROM memory_facts
WHERE user_id = 'default' AND embedding IS NOT NULL
ORDER BY distance
LIMIT 5;
```

**Relationships**: a relationship is a row in `memory_edges`: its two ends, its kind, and for a
relationship between entities what it says.

```sql
-- What the committee is related to, and how
SELECT e.predicate, other.name
FROM memory_edges e
JOIN memory_entities one   ON one.user_id = e.user_id AND one.id = e.src_id
JOIN memory_entities other ON other.user_id = e.user_id AND other.id = e.dst_id
WHERE e.rel = 'RELATES_TO' AND e.src_type = 'entity' AND e.dst_type = 'entity'
  AND one.name = 'Budget Committee';
```

### Redis - Cache Layer

**Purpose**: High-speed caching and temporary data storage

**Use Cases**:

- Working memory and the retrieval cache
- Sign-in sessions
- The conversation-state cache
- Background chat jobs and worker heartbeats
- The mark that holds a channel still while it is extracted

**Configuration**:

- Port: 6379
- Data: `./data/redis`
- Max Memory: 512MB
- Eviction: allkeys-lru

**Example Usage**:

```python
import redis

r = redis.Redis(host='localhost', port=6379)

# Cache a value for an hour (SET … EX; redis-py 8 deprecates setex)
r.set('cache:example', 'value', ex=3600)

# Retrieve cached value
cached = r.get('cache:example')
```

## Data Flow

### Memory Storage

```mermaid
sequenceDiagram
    participant API
    participant Postgres
    participant Redis

    API->>Postgres: Store the turn: transcript row and memory row
    Note over API,Postgres: One transaction
    API->>Redis: Add the turn to working memory
```

## Data Directories

All database data is stored in local bind mounts:

```
data/
├── postgres/          # PostgreSQL data files
└── redis/             # Redis persistence files
```

### Benefits

- **Easy Backups**: Simple directory copy
- **Portability**: Move between environments
- **Debugging**: Direct file access
- **No Orphaned Volumes**: Explicit data location

## Backup Strategies

### PostgreSQL Backup

Automated backup:
```bash
task db:backup
```

Manual backup:
```bash
docker exec agent-postgres pg_dump -U agent agent_memory > backup.sql
```

Restore:
```bash
task db:restore BACKUP_FILE=backup.sql
```

### Redis Backup

Redis automatically persists with AOF:
```bash
# Copy the appendonly.aof file
cp data/redis/appendonlydir/appendonly.aof.1.base.rdb backups/
```

### Full Backup

Copy entire data directory:
```bash
tar -czf agentx-backup-$(date +%Y%m%d).tar.gz data/
```

## Database Maintenance

### PostgreSQL

Vacuum and analyze:
```bash
docker exec agent-postgres psql -U agent -d agent_memory -c "VACUUM ANALYZE;"
```

Check database size:
```bash
docker exec agent-postgres psql -U agent -d agent_memory -c "SELECT pg_size_pretty(pg_database_size('agent_memory'));"
```

### Redis

Get memory stats:
```bash
docker exec agent-redis redis-cli INFO memory
```

## Connection Strings

### PostgreSQL

```
postgresql://agent:your_secure_password@localhost:5432/agent_memory
```

Python (psycopg2):
```python
import psycopg2

conn = psycopg2.connect(
    host="localhost",
    port=5432,
    database="agent_memory",
    user="agent",
    password="your_secure_password"
)
```

The API needs **PostgreSQL 15 or newer with pgvector 0.8 or newer**. The bundled image is
PostgreSQL 16 with pgvector 0.8.

The schema migrations create two roles that cannot log in, `agentx_memory` and
`agentx_memory_system`. The API switches to one of them inside a transaction so that row-level
security applies to the memory tables: a query sees one user's memory, and nothing if it named
no user. The bundled stack needs nothing from you. If you point the API at your own PostgreSQL
and its login role is not a superuser, give that role `CREATEROLE`, or create the two roles and
grant them to it before the first start:

```sql
CREATE ROLE agentx_memory NOLOGIN;
CREATE ROLE agentx_memory_system NOLOGIN;
GRANT agentx_memory, agentx_memory_system TO your_login_role;
```

### Redis

```
redis://localhost:6379
```

Python (redis-py 8), as the API's shared client builds it:
```python
import redis

r = redis.from_url(
    'redis://localhost:6379',
    decode_responses=True,
    legacy_responses=True,
)
```

redis-py 8 speaks RESP3 on the wire, so the API needs **Redis 6.0 or newer**. The
bundled stack ships Redis 7, so this only matters if `REDIS_URI` points at a Redis
you run yourself. `legacy_responses=True` keeps the RESP2 reply shapes, which the
stream readers (background chat jobs, detached-run tailing) parse. That is already
the library default, but pinning it means a future default can't change them.

## Performance Considerations

### PostgreSQL

- The bundled service runs on PostgreSQL's default settings with a 2 GB memory limit
- Vector indexes are fastest while they fit in memory: raise the limit and `shared_buffers` together
  as memory grows

### Redis

- Max memory: 512MB
- Eviction policy: allkeys-lru
- Persistence: AOF enabled

## Security

### Row-Level Security

Each of the ten memory tables forces row-level security. The API names the user at the start of each
transaction, and the database then shows and accepts that user's rows only; a transaction that names
nobody sees nothing. Maintenance that spans users (finding the
conversations to consolidate, decay, cleanup) runs under a second role made for it.

### Network Isolation

The compose file publishes the database ports on every interface of the host. For production:

```yaml
# docker-compose.yml
services:
  postgres:
    ports: []  # Remove port mapping
    networks:
      - internal  # Use internal network
```

### Authentication

Change default passwords in `docker-compose.yml`:

```yaml
environment:
  - POSTGRES_PASSWORD=${POSTGRES_PASSWORD}  # Use env var
```

### Encryption

For production, enable:

- SSL/TLS for PostgreSQL
- Redis AUTH password

## Monitoring

### Health Checks

All services have built-in health checks:

```bash
docker ps
```

Shows health status for each container.

### Database Shells

Access databases directly:

```bash
# PostgreSQL
task db:shell:postgres

# Redis
task db:shell:redis
```

## Troubleshooting

### Connection Refused

Check if services are running:
```bash
docker compose ps
```

### Data Corruption

Restore from backup:
```bash
task db:restore BACKUP_FILE=backups/latest.sql
```

### Disk Space

Check data directory sizes:
```bash
du -sh data/*
```

### Performance Issues

Check resource usage:
```bash
docker stats
```

## Upgrading

A stack that still has a Neo4j container starts with empty memory after the update. See
[From a version that runs Neo4j](../deployment/self-hosting.md#from-a-version-that-runs-neo4j).

## Next Steps

- [Database Migration Guide](../deployment/migration.md) - Data migration strategies
- [API Reference](../api/endpoints.md) - Database interactions via API
- [Development Tasks](../development/tasks.md) - Database management commands
