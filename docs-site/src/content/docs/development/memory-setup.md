# Memory System Setup Guide

Complete setup instructions for the AgentX memory system.

## Prerequisites

- Docker and Docker Compose (for containerized databases)
- Python 3.11+ with uv or pip
- OpenAI API key (for embeddings) or local model setup

## Quick Start

### 1. Start Database Services

Use the provided Docker Compose configuration:

```bash
# Create the data directories, then start PostgreSQL and Redis and wait until they are healthy
task db:init
task db:up

# Check the containers
task db:status

# Follow their logs
task db:logs
```

### 2. Apply the Schemas

```bash
task db:init:schemas
```

This applies the PostgreSQL schema with Alembic (`alembic upgrade head`), which creates the
extensions, the memory tables and their vector indexes, and then checks Redis. It is safe to run
again: only pending revisions are applied. To look at the result:

```bash
task db:verify:schemas
task db:shell:postgres     # then \dt memory_*
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```bash
# PostgreSQL Configuration
POSTGRES_URI=postgresql://agent:your_secure_password@localhost:5432/agent_memory

# Redis Configuration
REDIS_URI=redis://localhost:6379

# Embedding Provider
EMBEDDING_PROVIDER=openai  # or "local"
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1024
OPENAI_API_KEY=sk-your-api-key-here

# Local Embedding Model (if using local)
LOCAL_EMBEDDING_MODEL=BAAI/bge-m3

# Memory Settings
EPISODIC_RETENTION_DAYS=90
FACT_CONFIDENCE_THRESHOLD=0.7
SALIENCE_DECAY_RATE=0.95
MAX_WORKING_MEMORY_ITEMS=50

# Retrieval Settings
DEFAULT_TOP_K=10
RERANKING_ENABLED=true
```

### 4. Install Python Dependencies

Add required dependencies to your project:

```bash
# Using uv (recommended)
uv add redis sqlalchemy psycopg2-binary pgvector pydantic-settings

# For OpenAI embeddings
uv add openai

# For local embeddings
uv add sentence-transformers

# Optional: for entity extraction
uv add spacy
python -m spacy download en_core_web_sm
```

Or add to `pyproject.toml`:

```toml
[project]
dependencies = [
    "redis>=5.0.0",
    "sqlalchemy>=2.0.0",
    "psycopg2-binary>=2.9.0",
    "pgvector>=0.2.0",
    "pydantic-settings>=2.0.0",
    "openai>=1.0.0",  # For OpenAI embeddings
    "sentence-transformers>=2.2.0",  # For local embeddings
]
```

### 5. Verify Installation

Test the memory system:

```python
from agentx_ai.kit.agent_memory import AgentMemory, Turn
from uuid import uuid4

# Initialize memory
memory = AgentMemory(user_id="test_user", conversation_id=str(uuid4()))

# Store a test turn
turn = Turn(
    conversation_id=memory.conversation_id,
    index=0,
    role="user",
    content="Hello, this is a test message."
)
memory.store_turn(turn)

# Retrieve
context = memory.recall("test message")
print(context.to_context_string())

# Clean up
memory.close()
```

## Running the Consolidation Worker

The background consolidation worker should run as a separate process:

```bash
# Development (run from the api/ directory — it's a Django management command)
cd api && python manage.py consolidation_worker

# Production (with supervisor/systemd)
# See deployment section below
```

## Docker Compose Configuration

`docker-compose.yml` defines the memory system databases. In short:

```yaml
services:
  postgres:
    image: pgvector/pgvector:0.8.7-pg16
    container_name: agent-postgres
    ports:
      - "127.0.0.1:5432:5432"
    environment:
      - POSTGRES_USER=agent
      - POSTGRES_PASSWORD=your_secure_password
      - POSTGRES_DB=agent_memory
    volumes:
      - ./data/postgres:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U agent -d agent_memory"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7-alpine
    container_name: agent-redis
    ports:
      - "127.0.0.1:6379:6379"
    command: redis-server --appendonly yes --maxmemory 512mb --maxmemory-policy allkeys-lru
    volumes:
      - ./data/redis:/data
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5

  # Optional: Redis GUI
  redis-commander:
    image: rediscommander/redis-commander:latest
    container_name: agent-redis-gui
    ports:
      - "127.0.0.1:8081:8081"
    environment:
      - REDIS_HOSTS=local:redis:6379
    depends_on:
      - redis
```

## Development Workflow

### Testing Memory Operations

```python
# Test episodic memory
from agentx_ai.kit.agent_memory import AgentMemory, Turn
from uuid import uuid4

memory = AgentMemory(user_id="dev_user", conversation_id=str(uuid4()))

# Add multiple turns
for i, content in enumerate(["Hello", "How are you?", "Tell me about Python"]):
    turn = Turn(
        conversation_id=memory.conversation_id,
        index=i,
        role="user" if i % 2 == 0 else "assistant",
        content=content
    )
    memory.store_turn(turn)

# Test retrieval
context = memory.recall("Python programming", top_k=5)
print(f"Found {len(context.relevant_turns)} relevant turns")

# Test semantic memory
from agentx_ai.kit.agent_memory import Entity

entity = Entity(
    name="Python",
    type="ProgrammingLanguage",
    description="High-level programming language"
)
memory.upsert_entity(entity)

# Test procedural memory
memory.record_tool_usage(
    tool_name="code_interpreter",
    tool_input={"code": "print('hello')"},
    tool_output={"result": "hello"},
    success=True,
    latency_ms=150
)
```

### Monitoring

Check database health:

```bash
# PostgreSQL stats
docker exec agent-postgres psql -U agent -d agent_memory -c "SELECT schemaname, tablename, pg_size_pretty(pg_total_relation_size(schemaname||'.'||tablename)) AS size FROM pg_tables WHERE schemaname NOT IN ('pg_catalog', 'information_schema') ORDER BY pg_total_relation_size(schemaname||'.'||tablename) DESC;"

# Redis stats
docker exec agent-redis redis-cli INFO memory
```

## Troubleshooting

### PostgreSQL Connection Issues

```bash
# Check if PostgreSQL is running
docker ps | grep postgres

# Check logs
docker logs agent-postgres

# Test connection
docker exec agent-postgres pg_isready -U agent -d agent_memory
```

### Redis Connection Issues

```bash
# Check if Redis is running
docker ps | grep redis

# Test connection
docker exec agent-redis redis-cli ping
```

### Vector Index Issues

If vector searches are slow:

```sql
-- List the vector indexes of the memory tables
SELECT tablename, indexname FROM pg_indexes
WHERE tablename LIKE 'memory\_%' AND indexdef LIKE '%USING hnsw%';

-- Rebuild one if needed
REINDEX INDEX idx_memory_facts_embedding;
```

## Production Deployment

### Using Supervisor

Create `/etc/supervisor/conf.d/agentx-memory-worker.conf`:

```ini
[program:agentx-memory-worker]
command=/path/to/venv/bin/python manage.py consolidation_worker
directory=/path/to/agentx-source/api
user=agentx
autostart=true
autorestart=true
stderr_logfile=/var/log/agentx/memory-worker.err.log
stdout_logfile=/var/log/agentx/memory-worker.out.log
environment=PATH="/path/to/venv/bin"
```

### Using Systemd

Create `/etc/systemd/system/agentx-memory-worker.service`:

```ini
[Unit]
Description=AgentX Memory Consolidation Worker
After=network.target

[Service]
Type=simple
User=agentx
WorkingDirectory=/path/to/agentx-source/api
Environment="PATH=/path/to/venv/bin"
ExecStart=/path/to/venv/bin/python manage.py consolidation_worker
Restart=always

[Install]
WantedBy=multi-user.target
```

Then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable agentx-memory-worker
sudo systemctl start agentx-memory-worker
sudo systemctl status agentx-memory-worker
```

## Next Steps

1. Implement entity extraction (see `extraction/entities.py`)
2. Implement fact extraction (see `extraction/facts.py`)
3. Configure monitoring and alerting
4. Set up backup procedures for databases
5. Tune database parameters for your workload

## Related Documentation

- [Memory System Overview](../features/memory.md)
- [Memory Architecture](../architecture/memory.md)
- [Database Stack](../architecture/databases.md)
