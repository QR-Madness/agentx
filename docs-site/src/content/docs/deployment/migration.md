# Database Migration

Guide for backing up and restoring database data. AgentX stores all database data as bind mounts
under `./data/` (or `clusters/<name>/db/` for a cluster) — there are no Docker named volumes to
migrate.

## Backup and Restore

### PostgreSQL

Backup:
```bash
task db:backup
```

Restore:
```bash
task db:restore BACKUP_FILE=backups/postgres_20231127.sql
```

### Agent memory

`task memory:export` writes agent memory to a JSON file and `task memory:import` reads it back (see
[Export / Import Memory](../development/tasks.md#export--import-memory)). This is also how memory
moves from a version that keeps it in Neo4j: export before the update, import after it, as
described in [Updating from a version that runs Neo4j](self-hosting.md#from-a-version-that-runs-neo4j).

## Data Directories

All data stored in `./data/`:

```
data/
├── postgres/
└── redis/
```

See [Database Stack](../architecture/databases.md) for details.
