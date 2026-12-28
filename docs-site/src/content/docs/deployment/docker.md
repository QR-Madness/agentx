# Docker Deployment

Deploying AgentX with Docker.

## Quick Start

```bash
# Start all database services
task runners

# Or use Docker Compose directly
docker compose up -d --wait postgres redis
```

## Services

The project includes two database services:

| Service | Port | Purpose |
|---------|------|---------|
| PostgreSQL | 5432 | Agent memory, transcripts and vector search (pgvector) |
| Redis | 6379 | Caching and working memory |

Both listen only on the computer they run on. To connect from another one, forward the port over SSH:

```bash
ssh -L 5432:127.0.0.1:5432 you@your-server
```

`AGENTX_DB_BIND=0.0.0.0` in `.env` opens both to your whole network instead. Redis has no password, so
use that only where you trust every computer that can reach yours. Before version 28, Docker Engine
lets other computers on the same network reach a port even when it is published on 127.0.0.1.

### PostgreSQL with pgvector

Relational database with vector similarity search.

```bash
# Connect via psql
docker exec -it agent-postgres psql -U agent -d agent_memory

# Default credentials (from .env)
# Username: agent
# Password: changeme
# Database: agent_memory
```

### Redis

In-memory cache for working memory and session data.

```bash
# Connect via redis-cli
docker exec -it agent-redis redis-cli
```

## Docker Compose Commands

```bash
# Start services
docker-compose up -d

# Stop services
docker-compose down

# View logs
docker-compose logs -f

# View specific service logs
docker-compose logs -f postgres

# Restart a service
docker-compose restart postgres

# Remove volumes (WARNING: deletes data)
docker-compose down -v
```

## Data Persistence

Data is stored in local bind mounts under `./data/`:

```
data/
├── postgres/
└── redis/
```

### Initializing Data Directories

```bash
task db:init
```

## Environment Configuration

Configure services via `.env` file (copy from `.env.example`):

```bash
# Database password
POSTGRES_PASSWORD=your_secure_password

# PostgreSQL settings
POSTGRES_USER=agent
POSTGRES_DB=agent_memory
```

## Production Considerations

This page covers the **development** database stack. To run the API in a container, expose it
publicly, run multiple instances, or enable GPU acceleration, see
[Production](production.md) and [Clusters & Gateway](clusters.md).

### Security Checklist

- [ ] Change all default passwords in `.env`
- [ ] Use strong, unique passwords for each service
- [ ] Restrict network access (don't expose ports publicly)
- [ ] Enable SSL/TLS for database connections
- [ ] Set up firewall rules

### Backups

```bash
# Backup PostgreSQL
docker exec agent-postgres pg_dump -U agent agent_memory > backup.sql

# Backup Redis
docker exec agent-redis redis-cli BGSAVE
```

### Monitoring

Consider adding:

- Prometheus metrics exporters
- Grafana dashboards
- Log aggregation (ELK stack, Loki)
- Health check endpoints

### Resource Limits

Add resource constraints in `docker-compose.yml`:

```yaml
services:
  postgres:
    deploy:
      resources:
        limits:
          memory: 2G
          cpus: '1.0'
```

## Troubleshooting

### Port Conflicts

If ports are already in use:

```bash
# Check what's using a port
lsof -i :5432

# Use a different host port: set it in .env
POSTGRES_PORT=15432
```

### Connection Issues

```bash
# Verify containers are running
docker-compose ps

# Check container logs
docker-compose logs postgres

# Test connectivity
nc -zv localhost 5432
```

### Data Directory Permissions

```bash
# Fix permissions if needed
sudo chown -R $USER:$USER ./data
```

## See Also

- [docker-compose.yml](https://github.com/QR-Madness/agentx/blob/master/docker-compose.yml)
- [Database Migration Guide](migration.md)
- [Memory Setup](../development/memory-setup.md)
